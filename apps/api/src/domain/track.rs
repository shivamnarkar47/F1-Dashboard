use std::collections::{BTreeSet, HashMap};

use chrono::{DateTime, Utc};

use super::telemetry::{lap_window, parse_date, select_lap};
use super::{driver_acronym, driver_colour, driver_lookup};
use crate::dto::{TrackCar, TrackPoint, TrackResponse};
use crate::error::AppError;
use crate::openf1::client::OpenF1Client;
use crate::openf1::models::{CarData, Driver, Lap, Location, Position};

/// Circuit geometry for one lap plus the live car field at mid-lap.
pub async fn build_track(
    client: &OpenF1Client,
    session_key: i64,
    lap: Option<i32>,
    driver: Option<i64>,
) -> Result<TrackResponse, AppError> {
    let (drivers, laps) =
        tokio::try_join!(client.drivers(session_key), client.laps(session_key, None),)?;

    let total_laps = laps.iter().map(|lap| lap.lap_number).max().unwrap_or(0);
    let reference_driver = driver
        .or_else(|| fastest_lap_driver(&laps))
        .ok_or_else(|| AppError::NotFound("no completed laps for this session".into()))?;

    let reference_lap = select_lap(&laps, reference_driver, lap).ok_or_else(|| {
        let requested = lap.map(|number| format!(" {number}")).unwrap_or_default();
        AppError::NotFound(format!("no lap{requested} for driver {reference_driver}"))
    })?;
    let lap_number = reference_lap.lap_number;
    let (from, to) = lap_window(reference_lap)?;
    let mid = mid_lap_time(reference_lap)?;

    let reference_locations = client
        .location_window(session_key, Some(reference_driver), &from, &to)
        .await?;
    let path = to_path(&reference_locations);
    if path.len() < 2 {
        return Err(AppError::BadRequest(format!(
            "insufficient location data for driver {reference_driver} lap {lap_number}"
        )));
    }

    let (all_locations, positions, car_data) = tokio::try_join!(
        client.location_window(session_key, None, &from, &to),
        client.positions(session_key),
        client.car_data(session_key, reference_driver, &from, &to),
    )?;

    let sectors = split_sectors(&path);
    let drs_segments = build_drs_segments(&reference_locations, &car_data);
    let cars = build_cars(&drivers, &all_locations, &positions, mid);

    Ok(TrackResponse {
        lap: lap_number,
        total_laps,
        path,
        sectors,
        drs_segments,
        cars,
    })
}

fn fastest_lap_driver(laps: &[Lap]) -> Option<i64> {
    laps.iter()
        .filter(|lap| lap.is_pit_out_lap != Some(true))
        .filter(|lap| lap.lap_duration.is_some() && lap.date_start.is_some())
        .min_by(|a, b| {
            a.lap_duration
                .unwrap_or(f64::MAX)
                .partial_cmp(&b.lap_duration.unwrap_or(f64::MAX))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|lap| lap.driver_number)
}

fn mid_lap_time(lap: &Lap) -> Result<DateTime<Utc>, AppError> {
    let start = lap
        .date_start
        .as_deref()
        .and_then(parse_date)
        .ok_or_else(|| AppError::BadRequest("selected lap has no date_start".into()))?;
    let duration = lap
        .lap_duration
        .ok_or_else(|| AppError::BadRequest("selected lap has no duration".into()))?;
    Ok(start + chrono::Duration::milliseconds((duration * 500.0) as i64))
}

fn to_path(locations: &[Location]) -> Vec<TrackPoint> {
    let mut samples: Vec<(DateTime<Utc>, f64, f64)> = locations
        .iter()
        .filter_map(|location| {
            let date = parse_date(&location.date)?;
            Some((date, location.x?, location.y?))
        })
        .collect();
    samples.sort_by_key(|sample| sample.0);
    samples
        .into_iter()
        .map(|(_, x, y)| TrackPoint { x, y })
        .collect()
}

/// Three equal contiguous index chunks over the path.
fn split_sectors(path: &[TrackPoint]) -> Vec<Vec<TrackPoint>> {
    let first = path.len() / 3;
    let second = (path.len() * 2) / 3;
    vec![
        path[..first].to_vec(),
        path[first..second].to_vec(),
        path[second..].to_vec(),
    ]
}

/// Map high-DRS car-data samples onto the nearest GPS sample, then collapse
/// the result into contiguous `[start, end)` index ranges.
fn build_drs_segments(locations: &[Location], car: &[CarData]) -> Vec<Vec<usize>> {
    let mut stamps: Vec<(DateTime<Utc>, usize)> = locations
        .iter()
        .enumerate()
        .filter_map(|(index, location)| Some((parse_date(&location.date)?, index)))
        .collect();
    if stamps.is_empty() {
        return Vec::new();
    }
    stamps.sort_by_key(|stamp| stamp.0);
    let times: Vec<DateTime<Utc>> = stamps.iter().map(|(date, _)| *date).collect();

    let mut indices = BTreeSet::new();
    for sample in car {
        if sample.drs.unwrap_or(0) < 10 {
            continue;
        }
        let Some(date) = parse_date(&sample.date) else {
            continue;
        };
        let nearest = match times.binary_search(&date) {
            Ok(position) => position,
            Err(0) => 0,
            Err(position) if position >= times.len() => times.len() - 1,
            Err(position) => {
                let before = date.signed_duration_since(times[position - 1]);
                let after = times[position].signed_duration_since(date);
                if before <= after {
                    position - 1
                } else {
                    position
                }
            }
        };
        indices.insert(stamps[nearest].1);
    }

    compress_ranges(indices.into_iter().collect())
}

fn compress_ranges(indices: Vec<usize>) -> Vec<Vec<usize>> {
    let mut segments = Vec::new();
    let mut current: Option<(usize, usize)> = None;
    for index in indices {
        match current {
            Some((start, last)) if index == last + 1 => current = Some((start, index)),
            Some((start, last)) => {
                segments.push(vec![start, last + 1]);
                current = Some((index, index));
            }
            None => current = Some((index, index)),
        }
    }
    if let Some((start, last)) = current {
        segments.push(vec![start, last + 1]);
    }
    segments
}

fn build_cars(
    drivers: &[Driver],
    locations: &[Location],
    positions: &[Position],
    mid: DateTime<Utc>,
) -> Vec<TrackCar> {
    let lookup = driver_lookup(drivers);

    let mut by_driver: HashMap<i64, Vec<(DateTime<Utc>, f64, f64)>> = HashMap::new();
    for location in locations {
        let (Some(date), Some(x), Some(y)) = (parse_date(&location.date), location.x, location.y)
        else {
            continue;
        };
        by_driver
            .entry(location.driver_number)
            .or_default()
            .push((date, x, y));
    }

    let mut positions_by_driver: HashMap<i64, Vec<(DateTime<Utc>, i32)>> = HashMap::new();
    for position in positions {
        if let Some(date) = parse_date(&position.date) {
            positions_by_driver
                .entry(position.driver_number)
                .or_default()
                .push((date, position.position));
        }
    }
    for samples in positions_by_driver.values_mut() {
        samples.sort_by_key(|sample| sample.0);
    }

    let mut cars = Vec::new();
    for (driver_number, samples) in by_driver {
        let Some((sample_date, x, y)) = samples
            .iter()
            .min_by_key(|(date, _, _)| date.signed_duration_since(mid).num_milliseconds().abs())
        else {
            continue;
        };
        let sample_date = *sample_date;

        let position = positions_by_driver.get(&driver_number).and_then(|samples| {
            samples
                .iter()
                .rev()
                .find(|(date, _)| *date <= sample_date)
                .map(|(_, position)| *position)
        });

        let driver = lookup.get(&driver_number).copied();
        cars.push(TrackCar {
            driver_number: driver_number as i32,
            acronym: driver
                .map(driver_acronym)
                .unwrap_or_else(|| driver_number.to_string()),
            team_colour: driver
                .map(driver_colour)
                .unwrap_or_else(|| "#71717a".into()),
            x: *x,
            y: *y,
            position,
        });
    }

    cars.sort_by_key(|car| (car.position.unwrap_or(i32::MAX), car.driver_number));
    cars
}
