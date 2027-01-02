//! SkyCUA's action table: the order of every head's outputs, what each domain
//! may return, and the decoded action.
//!
//! The orders are the checkpoint's (upstream `unified_actions.py`, action
//! version 4). Moving an entry does not fail anything; it returns a different
//! action.

use serde::Serialize;

/// Coordinates are reported in `[0, COORDINATE_MAX]` along each axis.
pub const COORDINATE_MAX: f64 = 999.0;

macro_rules! ops {
    ($($variant:ident => $name:literal),* $(,)?) => {
        /// What an action does, in the operator head's order.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum Op { $($variant),* }

        impl Op {
            pub const ALL: [Op; 17] = [$(Op::$variant),*];

            pub fn name(self) -> &'static str {
                match self { $(Op::$variant => $name),* }
            }
        }
    };
}

ops! {
    Click => "click",
    DoubleClick => "double_click",
    RightClick => "right_click",
    LongPress => "long_press",
    Hover => "hover",
    Drag => "drag",
    Scroll => "scroll",
    Type => "type",
    Key => "key",
    Hotkey => "hotkey",
    NavigateBack => "navigate_back",
    NavigateHome => "navigate_home",
    OpenApp => "open_app",
    Wait => "wait",
    Done => "done",
    Fail => "fail",
    TripleClick => "triple_click",
}

impl Op {
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|op| op.name() == name)
    }

    fn is_spatial(self) -> bool {
        matches!(
            self,
            Op::Click
                | Op::DoubleClick
                | Op::RightClick
                | Op::LongPress
                | Op::Hover
                | Op::Drag
                | Op::Scroll
                | Op::TripleClick
        )
    }

    /// Whether a wide pointer distribution says the action is uncertain.
    pub fn needs_precision(self) -> bool {
        !matches!(
            self,
            Op::Scroll
                | Op::Key
                | Op::Hotkey
                | Op::Wait
                | Op::Done
                | Op::NavigateBack
                | Op::NavigateHome
                | Op::OpenApp
        )
    }
}

pub const DIRECTIONS: [&str; 4] = ["up", "down", "left", "right"];

pub const KEYS: [&str; 63] = [
    "Enter",
    "Tab",
    "Escape",
    "Backspace",
    "Delete",
    "Meta",
    "Space",
    "ArrowUp",
    "ArrowDown",
    "ArrowLeft",
    "ArrowRight",
    "Home",
    "End",
    "PageUp",
    "PageDown",
    "a",
    "b",
    "c",
    "d",
    "e",
    "f",
    "g",
    "h",
    "i",
    "j",
    "k",
    "l",
    "m",
    "n",
    "o",
    "p",
    "q",
    "r",
    "s",
    "t",
    "u",
    "v",
    "w",
    "x",
    "y",
    "z",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "F1",
    "F2",
    "F3",
    "F4",
    "F5",
    "F6",
    "F7",
    "F8",
    "F9",
    "F10",
    "F11",
    "F12",
];

pub const HOTKEYS: [&str; 35] = [
    "Control+a",
    "Control+b",
    "Control+c",
    "Control+d",
    "Control+e",
    "Control+f",
    "Control+g",
    "Control+h",
    "Control+i",
    "Control+j",
    "Control+k",
    "Control+l",
    "Control+m",
    "Control+n",
    "Control+o",
    "Control+p",
    "Control+q",
    "Control+r",
    "Control+s",
    "Control+t",
    "Control+u",
    "Control+v",
    "Control+w",
    "Control+x",
    "Control+y",
    "Control+z",
    "Control+Shift+t",
    "Control+Shift+s",
    "Alt+Tab",
    "Alt+F4",
    "Control+Enter",
    "Shift+Tab",
    "Meta+c",
    "Meta+v",
    "Meta+a",
];

/// The scroll amount that means "one viewport" and is left out of the JSON.
pub const DEFAULT_AMOUNT: u8 = 3;

/// The kind of screen an action is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Domain {
    Desktop,
    Browser,
    Mobile,
    /// Points at what the task names, and does nothing else.
    Grounding,
}

impl Domain {
    pub const ALL: [Domain; 4] = [
        Domain::Desktop,
        Domain::Browser,
        Domain::Mobile,
        Domain::Grounding,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Domain::Desktop => "desktop",
            Domain::Browser => "browser",
            Domain::Mobile => "mobile",
            Domain::Grounding => "grounding",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|domain| domain.name() == name)
    }

    /// Every action the domain has.
    pub fn support(self) -> Support {
        use Op::*;
        Support::of(match self {
            Domain::Desktop => &[
                Click,
                DoubleClick,
                TripleClick,
                RightClick,
                Hover,
                Drag,
                Scroll,
                Type,
                Key,
                Hotkey,
                Wait,
                Done,
                Fail,
            ],
            Domain::Browser => &[
                Click,
                DoubleClick,
                LongPress,
                Hover,
                Drag,
                Scroll,
                Type,
                Key,
                Hotkey,
                NavigateBack,
                NavigateHome,
                Wait,
                Done,
                Fail,
            ],
            Domain::Mobile => &[
                Click,
                DoubleClick,
                LongPress,
                Drag,
                Scroll,
                Type,
                Key,
                NavigateBack,
                NavigateHome,
                OpenApp,
                Wait,
                Done,
                Fail,
            ],
            Domain::Grounding => &[Click, Done],
        })
    }

    /// Whether `op` names a point here. `type` decides for itself, and only
    /// on the desktop.
    pub(crate) fn is_spatial(self, op: Op) -> bool {
        op.is_spatial() && !(op == Op::Scroll && self == Domain::Mobile)
    }

    /// The one index an argument head may return here, for an argument the
    /// domain's own protocol cannot express.
    pub(crate) fn forced(self, argument: Argument) -> Option<usize> {
        match argument {
            Argument::Select => Some(0),
            Argument::Clear | Argument::Enter | Argument::Grounded if self != Domain::Desktop => {
                Some(0)
            }
            // `KEYS[0]`, Enter.
            Argument::Key if self == Domain::Mobile => Some(0),
            Argument::Amount if self == Domain::Mobile => Some(usize::from(DEFAULT_AMOUNT) - 1),
            _ => None,
        }
    }
}

/// The set of operators a request allows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Support([bool; Op::ALL.len()]);

impl Support {
    pub fn of(ops: &[Op]) -> Self {
        let mut allowed = [false; Op::ALL.len()];
        for &op in ops {
            allowed[op as usize] = true;
        }
        Self(allowed)
    }

    pub fn contains(&self, op: Op) -> bool {
        self.0[op as usize]
    }

    pub fn remove(&mut self, op: Op) {
        self.0[op as usize] = false;
    }

    pub fn intersect(&mut self, other: &Support) {
        for (a, b) in self.0.iter_mut().zip(other.0) {
            *a &= b;
        }
    }

    pub fn is_empty(&self) -> bool {
        !self.0.contains(&true)
    }

    pub fn iter(&self) -> impl Iterator<Item = Op> + '_ {
        Op::ALL.into_iter().filter(|&op| self.contains(op))
    }
}

/// The argument heads, in the checkpoint's names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Argument {
    Key,
    Combo,
    Direction,
    Amount,
    Grounded,
    Clear,
    Enter,
    Select,
}

impl Argument {
    pub(crate) const ALL: [Argument; 8] = [
        Argument::Key,
        Argument::Combo,
        Argument::Direction,
        Argument::Amount,
        Argument::Grounded,
        Argument::Clear,
        Argument::Enter,
        Argument::Select,
    ];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Argument::Key => "key",
            Argument::Combo => "combo",
            Argument::Direction => "direction",
            Argument::Amount => "amount",
            Argument::Grounded => "grounded",
            Argument::Clear => "clear",
            Argument::Enter => "enter",
            Argument::Select => "select",
        }
    }

    pub(crate) fn choices(self) -> usize {
        match self {
            Argument::Key => KEYS.len(),
            Argument::Combo => HOTKEYS.len(),
            Argument::Direction => DIRECTIONS.len(),
            Argument::Amount => 8,
            _ => 2,
        }
    }
}

/// One GUI action. Coordinates run from 0 to [`COORDINATE_MAX`] on each axis.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Action {
    #[serde(serialize_with = "op_name")]
    pub kind: Op,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub y: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x2: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub y2: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub direction: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub combo: Option<&'static str>,
    /// The application `open_app` opens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "is_false")]
    pub clear: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub enter: bool,
    #[serde(skip_serializing_if = "is_default_amount")]
    pub amount: u8,
}

impl Action {
    pub(crate) fn new(kind: Op) -> Self {
        Self {
            kind,
            x: None,
            y: None,
            x2: None,
            y2: None,
            direction: None,
            text: None,
            key: None,
            combo: None,
            name: None,
            clear: false,
            enter: false,
            amount: DEFAULT_AMOUNT,
        }
    }

    /// Sets the next point from a patch and its 8 x 8 offset cell.
    pub(crate) fn push_cell(&mut self, patch: usize, offset: usize, (rows, cols): (usize, usize)) {
        let along = |cell: usize, step: usize, n: usize| {
            (cell as f64 + (step as f64 + 0.5) / 8.0) / n as f64 * COORDINATE_MAX
        };
        let x = Some(along(patch % cols, offset % 8, cols));
        let y = Some(along(patch / cols, offset / 8, rows));
        if self.x.is_none() {
            (self.x, self.y) = (x, y);
        } else {
            (self.x2, self.y2) = (x, y);
        }
    }

    /// The text field the writer has still to fill in.
    pub(crate) fn needs_text(&self) -> bool {
        matches!(self.kind, Op::Type | Op::OpenApp)
    }
}

fn op_name<S: serde::Serializer>(op: &Op, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(op.name())
}

fn is_false(flag: &bool) -> bool {
    !flag
}

fn is_default_amount(amount: &u8) -> bool {
    *amount == DEFAULT_AMOUNT
}
