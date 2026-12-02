//! `analyze`'s JSON, for other programs: a chart's statistics, and with `--footing` every note's
//! footing and every technique found. `ddr-trainer analyze` and `ddr-footing` both print it.

use std::fmt::Write as _;

use serde::Serialize;

use crate::chart_analyzer::{
    AnalyzedSegment, COSTS, Costs, Foot, MAX_COST, SETTINGS, Settings, Source, Technique,
    analyze_chart,
};
use crate::sim_loader::{ChartDifficulty, Note, SimFile, SingleChart, StepChart};

/// A cost's or setting's option: `--jack-base` for "jack base".
pub fn option(name: &str) -> String {
    format!("--{}", name.replace(' ', "-"))
}

/// `analyze`'s arguments, and every cost and setting with its default.
pub fn analyze_usage() -> String {
    let mut usage = format!(
        "usage: analyze <simfile> <difficulty> [--footing] [--<cost or setting> <value>]...\n\n\
         A simfile is a .sm or .ssc file, its song folder, or - for its text on stdin. --footing\n\
         adds every note's footing and every technique found, by note. A cost's base or speed can\n\
         be inf, which rules its event out unless there is no other way: it counts as {MAX_COST:e}, the\n\
         most any does.\n\ncosts (default):\n",
    );
    let mut costs = COSTS;
    for (name, value) in costs.parameters() {
        let _ = writeln!(usage, "  {:<30} {value}", option(name));
    }
    usage += "\nsettings (default):\n";
    for (name, value) in SETTINGS.values() {
        let _ = writeln!(usage, "  {:<30} {value}", option(name));
    }
    usage
}

/// What `analyze` is given.
#[derive(Debug)]
pub struct AnalyzeArgs<'a> {
    pub simfile: &'a str,
    pub difficulty: &'a str,
    pub costs: Costs,
    pub settings: Settings,
    /// Whether to print the footing too
    pub footing: bool,
}

pub fn analyze_args(args: &[String]) -> Result<AnalyzeArgs<'_>, String> {
    let (mut costs, mut settings, mut footing) = (COSTS, SETTINGS, false);
    let (mut given, mut positional) = (Vec::new(), Vec::new());
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        if !arg.starts_with("--") {
            positional.push(arg.as_str());
            continue;
        }
        let (flag, value) = match arg.split_once('=') {
            Some((flag, value)) => (flag, Some(value)),
            None => (arg.as_str(), None),
        };
        if flag == "--footing" {
            if value.is_some() {
                return Err("--footing takes no value".into());
            }
            if footing {
                return Err("--footing is given twice".into());
            }
            footing = true;
            continue;
        }
        let cost = costs.parameters().into_iter().map(|(name, _)| name).find(|name| option(name) == flag);
        let setting = settings.values().into_iter().map(|(name, _)| name).find(|name| option(name) == flag);
        if cost.is_none() && setting.is_none() {
            return Err(format!("unknown option {flag}\n\n{}", analyze_usage()));
        }
        if given.contains(&flag) {
            return Err(format!("{flag} is given twice"));
        }
        given.push(flag);
        let value = match value {
            Some(value) => value,
            None => args.next().ok_or_else(|| format!("{flag} needs a value"))?.as_str(),
        };
        let value: f64 = value.parse().map_err(|_| format!("{flag} takes a number, not {value}"))?;
        let set = match (cost, setting) {
            (Some(cost), _) => set_cost(&mut costs, cost, value),
            (_, Some(setting)) => settings.set(setting, value),
            (None, None) => unreachable!("an unknown option was refused"),
        };
        set.map_err(|must| format!("{flag} {must}, not {value}"))?;
    }
    match positional[..] {
        [simfile, difficulty] => Ok(AnalyzeArgs { simfile, difficulty, costs, settings, footing }),
        _ => Err(format!("analyze takes a simfile and a difficulty, then any costs and settings\n\n{}", analyze_usage())),
    }
}

/// Sets the cost called `name` (as in `Costs::parameters`), or says why `value` can't be it. A
/// penalty over `MAX_COST`, infinity too, is set to it.
pub fn set_cost(costs: &mut Costs, name: &str, value: f64) -> Result<(), String> {
    // A time, and a speed. The rest are penalties.
    let penalty = !matches!(name, "reference gap" | "max speed");
    let must = match name {
        _ if penalty && value == f64::INFINITY => None,
        _ if !value.is_finite() => Some(if penalty { "a number or inf" } else { "a finite number" }),
        "reference gap" if value <= 0.0 => Some("more than 0"),
        "max speed" if value < 0.0 => Some("0 or more"),
        _ => None,
    };
    if let Some(must) = must {
        return Err(format!("must be {must}"));
    }
    let mut parameters = costs.parameters();
    let (_, cost) = parameters.iter_mut().find(|(cost, _)| *cost == name).ok_or_else(|| format!("there is no cost called {name}"))?;
    **cost = if penalty { value.min(MAX_COST) } else { value };
    Ok(())
}

/// What `analyze` prints.
#[derive(Serialize)]
struct Analysis<'a> {
    title: &'a str,
    artist: &'a str,
    difficulty: ChartDifficulty,
    rating: f64,
    /// `analyzer_fingerprint` in hex: the same source gives the same statistics
    analyzer: String,
    /// Every cost, by name
    costs: Named,
    settings: Settings,
    /// `ChartStatistics::features`, in order
    features: Named,
    #[serde(skip_serializing_if = "Option::is_none")]
    footing: Option<FootingJson>,
}

/// `analyze --footing`'s footing. Notes are numbered over the whole chart, from 0, in time order.
#[derive(Serialize)]
struct FootingJson {
    segments: Vec<SegmentJson>,
    notes: Vec<NoteJson>,
    /// Every technique found, in order of its first note
    techniques: Vec<FoundJson>,
}

/// A run of notes footed on its own, from the feet at home (see `chart_analyzer::segments`).
#[derive(Serialize)]
struct SegmentJson {
    first_note: usize,
    notes: usize,
    /// What its footing's events cost (see `Solution::cost`)
    cost: f64,
    /// False if the search dropped branches: the footing may not be the cheapest
    exact: bool,
}

#[derive(Serialize)]
struct NoteJson {
    segment: usize,
    /// Seconds from beat 0
    time: f64,
    /// Beats from the first measure's start
    beat: f64,
    /// The arrows stepped on, left to right
    arrows: Vec<ArrowJson>,
    /// Holds a foot takes over from the other foot here, in a freeze switch
    regrabs: Vec<RegrabJson>,
    /// What the events of its step cost (see `Solution::note_costs`)
    cost: f64,
}

#[derive(Serialize)]
struct ArrowJson {
    /// left, down, up or right
    arrow: &'static str,
    /// tap, hold or roll
    note: &'static str,
    /// left or right, or null if neither foot can reach it (both are holding elsewhere)
    foot: Option<&'static str>,
    /// When a hold or roll ends, in seconds
    #[serde(skip_serializing_if = "Option::is_none")]
    end: Option<f64>,
}

#[derive(Serialize)]
struct RegrabJson {
    arrow: &'static str,
    foot: &'static str,
}

#[derive(Serialize)]
struct FoundJson {
    /// As in the statistics' names: jack, staircase, ...
    technique: String,
    /// The technique it is one kind of (full_crossover is a horizontal_crossover), if any
    #[serde(skip_serializing_if = "Option::is_none")]
    kind_of: Option<String>,
    /// notes (found in the notes alone), footing_event or footing_pattern
    source: &'static str,
    first_note: usize,
    /// How many it spans: 1 for an event
    notes: usize,
    /// Notes per second
    speed: f64,
}

pub const ARROW_NAMES: [&str; 4] = ["left", "down", "up", "right"];

pub fn foot_name(foot: Foot) -> &'static str {
    match foot {
        Foot::Left => "left",
        Foot::Right => "right",
    }
}

/// The footing of `segments` (a whole chart's), notes and techniques numbered over all of them.
fn footing_json(segments: &[AnalyzedSegment]) -> FootingJson {
    let mut json = FootingJson { segments: Vec::new(), notes: Vec::new(), techniques: Vec::new() };
    let mut first = 0;
    for (index, segment) in segments.iter().enumerate() {
        let footing = &segment.footing;
        json.segments.push(SegmentJson { first_note: first, notes: segment.notes.len(), cost: footing.cost, exact: footing.exact });
        for ((note, step), &cost) in segment.notes.iter().zip(&footing.steps).zip(&footing.note_costs) {
            let arrows = (0..4)
                .filter(|&arrow| note.steps(arrow))
                .map(|arrow| ArrowJson {
                    arrow: ARROW_NAMES[arrow],
                    note: match note.row[arrow] {
                        Note::HoldStart => "hold",
                        Note::RollStart => "roll",
                        _ => "tap",
                    },
                    foot: step.foot(arrow).map(foot_name),
                    end: note.hold_ends[arrow],
                })
                .collect();
            let regrabs = (0..4)
                .filter_map(|arrow| step.regrabber(arrow).map(|foot| RegrabJson { arrow: ARROW_NAMES[arrow], foot: foot_name(foot) }))
                .collect();
            json.notes.push(NoteJson { segment: index, time: note.time, beat: note.beat, arrows, regrabs, cost });
        }
        let mut found: Vec<_> = segment.from_notes.iter().chain(&footing.occurrences).collect();
        found.sort_by_key(|occurrence| occurrence.note);
        json.techniques.extend(found.into_iter().map(|occurrence| {
            let technique = occurrence.technique;
            FoundJson {
                technique: technique.key(),
                kind_of: Technique::ALL.into_iter().find(|parent| parent.kinds().contains(&technique)).map(Technique::key),
                source: match technique.source() {
                    Source::Notes => "notes",
                    Source::FootingEvent => "footing_event",
                    Source::FootingPattern => "footing_pattern",
                },
                first_note: first + occurrence.note,
                notes: occurrence.notes,
                speed: occurrence.speed,
            }
        }));
        first += segment.notes.len();
    }
    json
}

/// (name, value) pairs: a JSON object, in their order. A value that isn't finite is null.
struct Named(Vec<(String, f64)>);

impl Serialize for Named {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (name, value) in &self.0 {
            map.serialize_entry(name, value)?;
        }
        map.end()
    }
}

/// `sim`'s dance-single chart of `difficulty` (any case), analyzed with `costs` and `settings`, as
/// JSON. With `footing`, its footing too. `analyzer` is the analyzer's fingerprint.
pub fn analysis_json(
    sim: &SimFile,
    difficulty: &str,
    costs: &Costs,
    settings: &Settings,
    footing: bool,
    analyzer: u64,
) -> Result<String, String> {
    let singles: Vec<&SingleChart> = sim
        .step_charts
        .iter()
        .filter_map(|chart| match chart {
            StepChart::DanceSingle(single) => Some(single),
            StepChart::DanceDouble(_) => None,
        })
        .collect();
    let name = |chart: &SingleChart| format!("{:?}", chart.difficulty);
    let matching: Vec<&SingleChart> = singles.iter().copied().filter(|chart| name(chart).eq_ignore_ascii_case(difficulty)).collect();
    let chart = match matching[..] {
        [chart] => chart,
        [] if singles.is_empty() => return Err(format!("{} has no dance-single charts", sim.title)),
        [] => {
            let names: Vec<String> = singles.iter().map(|chart| name(chart)).collect();
            return Err(format!("{} has no {difficulty} chart (it has {})", sim.title, names.join(", ")));
        }
        _ => return Err(format!("{} has {} {difficulty} charts", sim.title, matching.len())),
    };
    let analysis = analyze_chart(chart, &chart.bpms, &chart.stops, costs, settings);
    let mut costs = *costs;
    let analysis = Analysis {
        title: &sim.title,
        artist: &sim.artist,
        difficulty: chart.difficulty,
        rating: chart.rating,
        analyzer: format!("{analyzer:016x}"),
        costs: Named(costs.parameters().iter().map(|(name, value)| (name.replace(' ', "_"), **value)).collect()),
        settings: *settings,
        features: Named(analysis.stats.features()),
        footing: footing.then(|| footing_json(&analysis.segments)),
    };
    serde_json::to_string_pretty(&analysis).map_err(|e| e.to_string())
}
