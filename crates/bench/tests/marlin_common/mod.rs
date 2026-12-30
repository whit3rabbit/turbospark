//! Which Marlin install a gate runs on.

use std::path::PathBuf;

const INSTALLS: [(&str, &str); 4] = [
    ("marlin4b", "TURBOSPARK_MARLIN4B_INSTALL_DIR"),
    ("marlin9b", "TURBOSPARK_MARLIN9B_INSTALL_DIR"),
    ("marlin4b-mtp", "TURBOSPARK_MARLIN4B_MTP_INSTALL_DIR"),
    ("marlin9b-mtp", "TURBOSPARK_MARLIN9B_MTP_INSTALL_DIR"),
];

/// The catalog alias and directory of the one install named by the
/// environment. More than one is an error: a peak footprint and a digest
/// both describe a process that opened a single model.
pub fn install() -> Option<(&'static str, PathBuf)> {
    let mut set = INSTALLS
        .iter()
        .filter_map(|(alias, var)| std::env::var_os(var).map(|dir| (*alias, PathBuf::from(dir))));
    let first = set.next();
    assert!(
        set.next().is_none(),
        "set exactly one Marlin install variable per process"
    );
    first
}
