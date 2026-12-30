//! Where an install gets `preprocessor_config.json` when the repository does
//! not publish one, against a loopback server. The network catalog guard asks
//! the same function, so this is also what keeps it from reporting rows that
//! install fine, and from passing rows that do not.

use std::io::{BufRead, BufReader, Write};
use std::net::TcpListener;

use turbospark_catalog::{fetch_preprocessor_config, set_hf_endpoint_override, Client, RepoRef};

/// Answers `/<owner>/<case>/resolve/<rev>/<file>` from `files`, 404 otherwise.
fn serve(files: &'static [(&'static str, &'static str, &'static str)]) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let url = format!("http://{}", listener.local_addr().expect("address"));
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { return };
            let mut reader = BufReader::new(stream.try_clone().expect("clone"));
            let mut request = String::new();
            while reader.read_line(&mut request).unwrap_or(0) > 2 {}
            let path = request.split_whitespace().nth(1).unwrap_or("");
            let hit = files.iter().find(|(case, name, _)| {
                path.contains(&format!("/{case}/")) && path.ends_with(&format!("/{name}"))
            });
            let (status, body) = hit.map_or(("404 Not Found", ""), |(_, _, b)| ("200 OK", *b));
            let _ = write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
        }
    });
    url
}

#[test]
fn a_missing_preprocessor_config_follows_the_repositorys_processor_config() {
    set_hf_endpoint_override(Some(serve(&[
        ("flat", "preprocessor_config.json", r#"{"a":1}"#),
        (
            "flat",
            "processor_config.json",
            r#"{"image_processor":{"a":2}}"#,
        ),
        (
            "nested",
            "processor_config.json",
            r#"{"image_processor":{"a":3}}"#,
        ),
        ("other", "processor_config.json", r#"{"patch_size":14}"#),
    ])));
    let client = Client::with_token(None);
    let ask = |case: &str, vision_only| {
        fetch_preprocessor_config(
            &client,
            &RepoRef::new(format!("test/{case}"), "main"),
            vision_only,
        )
        .map(|found| {
            found.map(|b| {
                serde_json::from_slice::<serde_json::Value>(&b).expect("json")["a"].clone()
            })
        })
    };

    for vision_only in [false, true] {
        assert_eq!(ask("flat", vision_only), Ok(Some(1.into())));
        assert_eq!(ask("nested", vision_only), Ok(Some(3.into())));
        assert!(ask("neither", vision_only).is_err());
    }
    // Only a tower install reads the un-nested file itself, so only it may
    // go on without the flat one.
    assert_eq!(ask("other", true), Ok(None));
    assert!(ask("other", false).is_err());
    set_hf_endpoint_override(None);
}
