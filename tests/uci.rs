use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

/// Sends `input` to the engine and returns what it printed up to `bestmove`.
fn engine(input: &str) -> Vec<String> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_stardust"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    stdin.write_all(input.as_bytes()).unwrap();
    stdin.flush().unwrap();
    let mut out = Vec::new();
    for line in BufReader::new(child.stdout.take().unwrap()).lines() {
        let line = line.unwrap();
        let done = line.starts_with("bestmove ");
        out.push(line);
        if done {
            break;
        }
    }
    writeln!(stdin, "quit").unwrap();
    child.wait().unwrap();
    out
}

#[test]
fn multipv_option_prints_one_line_per_rank() {
    let out = engine("uci\nsetoption name MultiPV value 3\nposition startpos\ngo depth 5\n");
    assert!(out.iter().any(|l| l == "option name MultiPV type spin default 1 min 1 max 256"));
    let last: Vec<&String> = out.iter().filter(|l| l.starts_with("info depth 5 ")).collect();
    assert_eq!(last.len(), 3, "{out:?}");
    for (k, line) in last.iter().enumerate() {
        assert!(line.contains(&format!(" multipv {} ", k + 1)), "{line}");
    }
    let best = out.last().unwrap().split_whitespace().nth(1).unwrap();
    assert_eq!(last[0].split(" pv ").nth(1).unwrap().split_whitespace().next(), Some(best));
}

#[test]
fn default_output_has_no_multipv_field() {
    let out = engine("uci\nposition startpos\ngo depth 3\n");
    assert!(out.iter().any(|l| l.starts_with("info depth 3 ")));
    assert!(!out.iter().any(|l| l.contains(" multipv ")));
}
