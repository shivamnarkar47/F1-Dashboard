//! Strategy optimizer orchestration.
//!
//! This is deliberately actual-data-first: it fits degradation from the
//! selected race's real laps, parses that race's neutralisations, and only then
//! solves. The winner's and selected driver's real stints are modelled on the
//! same curves so the comparison is apples-to-apples.

use std::collections::{HashMap, HashSet};

use chrono::{DateTime, Utc};

use super::degradation::{build_clean_laps, fit_models, Compound, DegradationModel};
use super::solver::{solve, SolverConfig, SolverModel, StintPlan};
use crate::domain::telemetry::parse_date;
use crate::domain::{driver_acronym, driver_colour};
use crate::dto::{
    StrategyActual, StrategyActualStint, StrategyCompoundModel, StrategyDataQuality,
    StrategyNeutralWindow, StrategyOptimal, StrategyOptimization, StrategyScatterPoint,
};
use crate::error::AppError;
use crate::openf1::client::OpenF1Client;
use crate::openf1::models::{Driver, Lap, Pit, RaceControl, SessionResult, Stint};

const DEFAULT_FUEL_EFFECT: f64 = 0.033;
const DEFAULT_PIT_LOSS: f64 = 24.0;

#[derive(Debug, Clone, Copy, Default)]
pub struct OptimizerParams {
    pub driver_number: Option<i64>,
    pub include_sc_windows: bool,
    pub pit_loss_override_s: Option<f64>,
    pub fuel_effect_s: Option<f64>,
}

pub async fn build_optimal(
    client: &OpenF1Client,
    session_key: i64,
    params: OptimizerParams,
) -> Result<StrategyOptimization, AppError> {
    let sessions = client.session_by_key(session_key).await?;
    let session = sessions
        .into_iter()
        .next()
        .ok_or_else(|| AppError::NotFound(format!("session {session_key}")))?;

    let (drivers, laps, stints, pits, race_control, results) = tokio::try_join!(
        client.drivers(session_key),
        client.laps(session_key, None),
        client.stints(session_key),
        client.pit(session_key),
        client.race_control(session_key),
        client.session_results(session_key),
    )?;

    if results.is_empty() {
        return Err(AppError::BadRequest(
            "strategy optimizer requires a Race or Sprint session with results".into(),
        ));
    }

    let total_laps = laps
        .iter()
        .map(|lap| lap.lap_number)
        .max()
        .unwrap_or(0)
        .max(
            results
                .iter()
                .filter_map(|result| result.number_of_laps)
                .max()
                .unwrap_or(0),
        )
        .max(1);

    let dry_race = stints
        .iter()
        .all(|stint| Compound::parse(&stint.compound).is_dry());
    let sprint = session.session_name.to_uppercase().contains("SPRINT");

    let windows = neutral_windows(&race_control, &laps, total_laps, &results);
    let neutral_laps: HashSet<i32> = windows
        .iter()
        .flat_map(|window| window.lap_start.max(1)..=window.lap_end.min(total_laps))
        .collect();

    let pit_loss_s = params
        .pit_loss_override_s
        .map(|value| value.clamp(5.0, 60.0))
        .unwrap_or_else(|| median_pit_loss(&pits, &neutral_laps));
    let fuel_effect_s = params
        .fuel_effect_s
        .map(|value| value.clamp(0.0, 0.1))
        .unwrap_or(DEFAULT_FUEL_EFFECT);

    let clean = build_clean_laps(
        &laps,
        &stints,
        &pits,
        &neutral_laps,
        total_laps,
        fuel_effect_s,
    );
    let reference_pace = median_f64(clean.iter().map(|lap| lap.corrected_time).collect());
    let models = fit_models(&clean, reference_pace);
    let solver_models = models_to_solver(&models);
    let max_stint = max_stints(&stints, total_laps);
    let require_two = dry_race && !sprint;

    let mut sc_pit_laps = vec![false; total_laps as usize + 1];
    for window in &windows {
        if window.kind == "RED" {
            continue;
        }
        for lap in window.lap_start.max(1)..=window.lap_end.min(total_laps) {
            sc_pit_laps[lap as usize] = true;
        }
    }

    let config = SolverConfig {
        total_laps,
        models: solver_models,
        max_stint,
        pit_loss_s,
        max_stops: 3,
        min_stops: if require_two { 1 } else { 0 },
        require_two_compounds: require_two,
        sc_pit_laps: sc_pit_laps.clone(),
        include_sc_windows: params.include_sc_windows,
    };

    let output = solve(&config);
    let best = output.best.ok_or_else(|| {
        AppError::BadRequest("no legal strategy could be built from this session".into())
    })?;
    let best_time = best.total_time_s;

    let winner = winner_result(&results)
        .ok_or_else(|| AppError::BadRequest("no classified winner in session results".into()))?;

    let winner_actual = actual_strategy(
        &drivers,
        winner.driver_number,
        &stints,
        &pits,
        &models,
        total_laps,
        pit_loss_s,
        &sc_pit_laps,
        params.include_sc_windows,
        &best,
        best_time,
    )?;

    let driver_comparison = match params.driver_number {
        Some(number) => {
            if !drivers.iter().any(|driver| driver.driver_number == number) {
                return Err(AppError::BadRequest(format!(
                    "driver {number} not in session"
                )));
            }
            Some(actual_strategy(
                &drivers,
                number,
                &stints,
                &pits,
                &models,
                total_laps,
                pit_loss_s,
                &sc_pit_laps,
                params.include_sc_windows,
                &best,
                best_time,
            )?)
        }
        None => None,
    };

    let mut plans: Vec<StintPlan> = vec![best.clone()];
    for plan in output.by_stops {
        if plan.total_time_s < best_time - 1e-9 && !same_plan(&best, &plan) {
            plans.push(plan);
        }
    }
    plans.sort_by(|a, b| {
        a.total_time_s
            .partial_cmp(&b.total_time_s)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let optimal_strategies = plans
        .iter()
        .enumerate()
        .map(|(index, plan)| StrategyOptimal {
            rank: index as i32 + 1,
            stops: plan.stops,
            compounds: plan
                .compounds
                .iter()
                .map(|compound| compound.as_str().to_string())
                .collect(),
            pit_laps: plan.pit_laps.clone(),
            stint_lengths: plan.stint_lengths.clone(),
            projected_time_s: round3(plan.total_time_s),
            delta_to_best_s: round3(plan.total_time_s - best_time),
        })
        .collect();

    let degradation_models = models
        .iter()
        .map(|model| StrategyCompoundModel {
            compound: model.compound.as_str().to_string(),
            base_offset_s: round3(model.base_offset_s),
            linear_deg_s_per_lap: round4(model.linear_s_per_lap),
            quadratic_term: model.quadratic_term.map(round6),
            sample_count: model.sample_count as i32,
            r2: round4(model.r2),
            confidence: model.confidence.as_str().to_string(),
            scatter: model
                .scatter
                .iter()
                .map(|point| StrategyScatterPoint {
                    tyre_age: point.tyre_age,
                    lap_time: round3(point.lap_time),
                    corrected_time: round3(point.corrected_time),
                })
                .collect(),
        })
        .collect();

    let mut compounds_used: Vec<String> = stints
        .iter()
        .map(|stint| Compound::parse(&stint.compound).as_str().to_string())
        .collect();
    compounds_used.sort();
    compounds_used.dedup();

    Ok(StrategyOptimization {
        session_key: session_key as i32,
        total_laps,
        dry_race,
        pit_loss_s: round3(pit_loss_s),
        fuel_effect_s: round4(fuel_effect_s),
        retrieved_at: Utc::now().to_rfc3339(),
        source: "openf1".to_string(),
        degradation_models,
        optimal_strategies,
        winner_actual,
        driver_comparison,
        sc_vsc_windows: windows,
        data_quality: StrategyDataQuality {
            clean_laps: clean.len() as i32,
            neutral_laps: neutral_laps.len() as i32,
            compounds_used,
        },
    })
}

fn models_to_solver(models: &[DegradationModel]) -> [SolverModel; 3] {
    let mut output = [
        SolverModel {
            base: 90.0,
            linear: 0.06,
            quadratic: None,
        },
        SolverModel {
            base: 90.0,
            linear: 0.06,
            quadratic: None,
        },
        SolverModel {
            base: 90.0,
            linear: 0.06,
            quadratic: None,
        },
    ];
    for model in models {
        if let Some(index) = model.compound.index() {
            output[index] = SolverModel {
                base: model.base_offset_s,
                linear: model.linear_s_per_lap,
                quadratic: model.quadratic_term,
            };
        }
    }
    output
}

fn max_stints(stints: &[Stint], total_laps: i32) -> [i32; 3] {
    let mut observed = [0i32; 3];
    for stint in stints {
        if let Some(index) = Compound::parse(&stint.compound).index() {
            let length = (stint.lap_end - stint.lap_start + 1).max(1);
            observed[index] = observed[index].max(length);
        }
    }
    let mut output = [34i32; 3];
    for (index, value) in observed.iter().enumerate() {
        if *value > 0 {
            output[index] = (*value + 4).clamp(8, 40);
        }
    }
    for value in output.iter_mut() {
        *value = (*value).min(total_laps.max(1));
    }
    output
}

fn same_plan(a: &StintPlan, b: &StintPlan) -> bool {
    a.pit_laps == b.pit_laps && a.compounds == b.compounds && a.stint_lengths == b.stint_lengths
}

fn winner_result(results: &[SessionResult]) -> Option<&SessionResult> {
    results
        .iter()
        .filter(|result| !result.dnf.unwrap_or(false) && !result.dsq.unwrap_or(false))
        .min_by_key(|result| result.position.unwrap_or(i32::MAX))
}

#[allow(clippy::too_many_arguments)]
fn actual_strategy(
    drivers: &[Driver],
    driver_number: i64,
    stints: &[Stint],
    pits: &[Pit],
    models: &[DegradationModel],
    total_laps: i32,
    pit_loss_s: f64,
    sc_pit_laps: &[bool],
    include_sc: bool,
    best: &StintPlan,
    best_time: f64,
) -> Result<StrategyActual, AppError> {
    let mut driver_stints: Vec<&Stint> = stints
        .iter()
        .filter(|stint| stint.driver_number == driver_number)
        .collect();
    driver_stints.sort_by_key(|stint| stint.lap_start);
    if driver_stints.is_empty() {
        return Err(AppError::BadRequest(format!(
            "no stint data for driver {driver_number}"
        )));
    }

    let actual_stints: Vec<StrategyActualStint> = driver_stints
        .iter()
        .map(|stint| StrategyActualStint {
            compound: Compound::parse(&stint.compound).as_str().to_string(),
            lap_start: stint.lap_start,
            lap_end: stint.lap_end,
            tyre_age_at_start: stint.tyre_age_at_start,
        })
        .collect();

    let mut pit_laps: Vec<i32> = pits
        .iter()
        .filter(|pit| pit.driver_number == driver_number)
        .map(|pit| pit.lap_number)
        .filter(|lap| *lap >= 1 && *lap <= total_laps)
        .collect();
    pit_laps.sort_unstable();
    pit_laps.dedup();
    if pit_laps.is_empty() {
        pit_laps = driver_stints
            .iter()
            .take(driver_stints.len().saturating_sub(1))
            .map(|stint| stint.lap_end)
            .collect();
    }

    let mut modeled_time = 0.0;
    for stint in &driver_stints {
        let compound = Compound::parse(&stint.compound);
        let end = stint.lap_end.min(total_laps);
        for lap in stint.lap_start..=end {
            let age = stint.tyre_age_at_start + (lap - stint.lap_start);
            modeled_time += predict(models, compound, age.max(0));
        }
    }
    for lap in &pit_laps {
        modeled_time += pit_cost(pit_loss_s, sc_pit_laps, include_sc, *lap);
    }

    let delta = modeled_time - best_time;

    // Approximate decomposition: compound choice on actual lap windows vs pit timing.
    let optimal_per_lap = expand_plan(best, total_laps);
    let mut compound_delta = 0.0;
    let mut compound_laps = 0usize;
    for stint in &driver_stints {
        let compound = Compound::parse(&stint.compound);
        let end = stint.lap_end.min(total_laps);
        for lap in stint.lap_start..=end {
            if let Some(&(optimal_compound, optimal_age)) = optimal_per_lap.get(&lap) {
                let actual_age = stint.tyre_age_at_start + (lap - stint.lap_start);
                compound_delta += predict(models, compound, actual_age.max(0))
                    - predict(models, optimal_compound, optimal_age);
                compound_laps += 1;
            }
        }
    }

    let driver = drivers
        .iter()
        .find(|driver| driver.driver_number == driver_number);
    let acronym = driver
        .map(driver_acronym)
        .unwrap_or_else(|| driver_number.to_string());
    let team_colour = driver
        .map(driver_colour)
        .unwrap_or_else(|| "#71717a".to_string());

    Ok(StrategyActual {
        driver_number: driver_number as i32,
        acronym,
        team_colour,
        stints: actual_stints,
        pit_laps,
        modeled_time_s: round3(modeled_time),
        delta_to_optimal_s: round3(delta),
        compound_delta_s: if compound_laps > 0 {
            Some(round3(compound_delta))
        } else {
            None
        },
        pit_timing_delta_s: if compound_laps > 0 {
            Some(round3(delta - compound_delta))
        } else {
            None
        },
    })
}

fn expand_plan(plan: &StintPlan, total_laps: i32) -> HashMap<i32, (Compound, i32)> {
    let mut output = HashMap::new();
    let mut lap = 1;
    for (index, compound) in plan.compounds.iter().enumerate() {
        let length = plan.stint_lengths.get(index).copied().unwrap_or(0);
        for offset in 0..length {
            let lap_number = lap + offset;
            if lap_number > total_laps {
                break;
            }
            output.insert(lap_number, (*compound, offset));
        }
        lap += length;
    }
    output
}

fn predict(models: &[DegradationModel], compound: Compound, age: i32) -> f64 {
    models
        .iter()
        .find(|model| model.compound == compound)
        .map(|model| model.predict(age as f64))
        .unwrap_or(90.0 + 0.06 * age as f64)
}

fn pit_cost(pit_loss_s: f64, sc_pit_laps: &[bool], include_sc: bool, lap: i32) -> f64 {
    if include_sc && sc_pit_laps.get(lap as usize).copied().unwrap_or(false) {
        pit_loss_s * 0.55
    } else {
        pit_loss_s
    }
}

fn median_pit_loss(pits: &[Pit], neutral_laps: &HashSet<i32>) -> f64 {
    let values: Vec<f64> = pits
        .iter()
        .filter(|pit| !neutral_laps.contains(&pit.lap_number))
        .filter_map(|pit| pit.pit_duration)
        .filter(|value| value.is_finite() && *value >= 15.0 && *value <= 45.0)
        .collect();
    if values.is_empty() {
        DEFAULT_PIT_LOSS
    } else {
        median_f64(values)
    }
}

fn median_f64(mut values: Vec<f64>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let len = values.len();
    if len.is_multiple_of(2) {
        (values[len / 2 - 1] + values[len / 2]) / 2.0
    } else {
        values[len / 2]
    }
}

fn neutral_windows(
    events: &[RaceControl],
    laps: &[Lap],
    total_laps: i32,
    results: &[SessionResult],
) -> Vec<StrategyNeutralWindow> {
    let reference_driver = winner_result(results).map(|result| result.driver_number);
    let mut timeline: Vec<(DateTime<Utc>, i32)> = laps
        .iter()
        .filter(|lap| Some(lap.driver_number) == reference_driver)
        .filter_map(|lap| {
            let date = parse_date(lap.date_start.as_deref()?)?;
            Some((date, lap.lap_number))
        })
        .collect();
    if timeline.is_empty() {
        timeline = laps
            .iter()
            .filter_map(|lap| {
                let date = parse_date(lap.date_start.as_deref()?)?;
                Some((date, lap.lap_number))
            })
            .collect();
    }
    timeline.sort_by_key(|entry| entry.0);

    let infer_lap = |date: &str| -> i32 {
        let Some(date) = parse_date(date) else {
            return 1;
        };
        let mut lap = 1;
        for (time, number) in &timeline {
            if *time <= date {
                lap = *number;
            } else {
                break;
            }
        }
        lap.clamp(1, total_laps.max(1))
    };

    let mut sorted: Vec<&RaceControl> = events.iter().collect();
    sorted.sort_by(|a, b| a.date.cmp(&b.date));

    let mut windows: Vec<StrategyNeutralWindow> = Vec::new();
    let mut open: Option<(String, i32)> = None;

    for event in sorted {
        let lap = event
            .lap_number
            .unwrap_or_else(|| infer_lap(&event.date))
            .clamp(1, total_laps.max(1));
        let message = event.message.to_uppercase();
        let flag = event.flag.as_deref().unwrap_or("").to_uppercase();

        if let Some((kind, start)) = open.clone() {
            let closes = match kind.as_str() {
                "RED" => {
                    flag == "GREEN"
                        || message.contains("TRACK CLEAR")
                        || message.contains("RESUMED")
                        || message.contains("RESTART")
                        || message.contains("GREEN LIGHT")
                }
                "VSC" => {
                    message.contains("ENDING")
                        || message.contains("TRACK CLEAR")
                        || (flag == "GREEN" && message.contains("TRACK"))
                }
                "SC" => {
                    message.contains("IN THIS LAP")
                        || message.contains("ENDING")
                        || message.contains("TRACK CLEAR")
                        || (flag == "GREEN" && message.contains("TRACK"))
                }
                _ => false,
            };
            if closes && lap >= start {
                windows.push(StrategyNeutralWindow {
                    lap_start: start,
                    lap_end: lap,
                    kind,
                });
                open = None;
            }
        }

        if open.is_none() {
            let start_kind = if flag == "RED" || message.starts_with("RED FLAG") {
                Some("RED")
            } else if message.contains("VIRTUAL SAFETY CAR")
                && !message.contains("ENDING")
                && !message.contains("MAY OVERTAKE")
            {
                Some("VSC")
            } else if message.contains("SAFETY CAR")
                && (message.contains("DEPLOYED") || message.contains("ON TRACK"))
                && !message.contains("IN THIS LAP")
                && !message.contains("MAY OVERTAKE")
                && !message.contains("ENDING")
            {
                Some("SC")
            } else {
                None
            };
            if let Some(kind) = start_kind {
                open = Some((kind.to_string(), lap));
            }
        }
    }

    if let Some((kind, start)) = open {
        let cap = if kind == "RED" { 2 } else { 5 };
        windows.push(StrategyNeutralWindow {
            lap_start: start,
            lap_end: (start + cap).min(total_laps.max(1)),
            kind,
        });
    }

    for window in &mut windows {
        let cap = if window.kind == "RED" { 3 } else { 6 };
        if window.lap_end - window.lap_start > cap {
            window.lap_end = window.lap_start + cap;
        }
        window.lap_end = window.lap_end.min(total_laps.max(1));
    }
    windows.sort_by_key(|window| (window.lap_start, window.lap_end));

    let mut merged: Vec<StrategyNeutralWindow> = Vec::new();
    for window in windows {
        if let Some(last) = merged.last_mut() {
            if last.kind == window.kind && window.lap_start <= last.lap_end + 1 {
                last.lap_end = last.lap_end.max(window.lap_end);
                continue;
            }
        }
        merged.push(window);
    }
    merged
}

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

fn round4(value: f64) -> f64 {
    (value * 10_000.0).round() / 10_000.0
}

fn round6(value: f64) -> f64 {
    (value * 1_000_000.0).round() / 1_000_000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openf1::models::RaceControl;

    #[test]
    fn red_flag_is_closed_by_track_clear() {
        let events = vec![
            RaceControl {
                date: "2024-04-07T06:00:00+00:00".into(),
                lap_number: Some(1),
                category: "Flag".into(),
                flag: Some("RED".into()),
                scope: Some("Track".into()),
                message: "RED FLAG".into(),
                ..Default::default()
            },
            RaceControl {
                date: "2024-04-07T06:05:00+00:00".into(),
                lap_number: Some(2),
                category: "Flag".into(),
                flag: Some("CLEAR".into()),
                scope: Some("Track".into()),
                message: "TRACK CLEAR".into(),
                ..Default::default()
            },
        ];
        let windows = neutral_windows(&events, &[], 50, &[]);
        assert_eq!(windows.len(), 1);
        assert_eq!(windows[0].kind, "RED");
        assert_eq!(windows[0].lap_start, 1);
        assert_eq!(windows[0].lap_end, 2);
    }

    #[test]
    fn message_only_safety_car_is_detected() {
        let events = vec![
            RaceControl {
                date: "2024-06-09T18:00:00+00:00".into(),
                lap_number: Some(20),
                category: "Other".into(),
                message: "SAFETY CAR DEPLOYED".into(),
                ..Default::default()
            },
            RaceControl {
                date: "2024-06-09T18:04:00+00:00".into(),
                lap_number: Some(24),
                category: "Other".into(),
                message: "SAFETY CAR IN THIS LAP".into(),
                ..Default::default()
            },
        ];
        let windows = neutral_windows(&events, &[], 70, &[]);
        assert_eq!(windows.len(), 1);
        assert_eq!(windows[0].kind, "SC");
        assert_eq!(windows[0].lap_start, 20);
        assert_eq!(windows[0].lap_end, 24);
    }
}
