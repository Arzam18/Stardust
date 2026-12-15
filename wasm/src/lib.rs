//! Stardust compiled for web browsers.
//!
//! The page writes bytes to memory from `reserve`, then calls `load_net` (the
//! bytes are the network) or `ask` (a question), and reads `answer_len` bytes
//! of JSON from `answer_ptr`. The network comes separately so the rules work
//! while it downloads. There is one thread, so the locks never wait.
use stardust::eval::Evaluator;
use stardust::nnue::Network;
use stardust::play;
use stardust::search::Searcher;
use std::sync::{Arc, Mutex, OnceLock};

const HASH_MB: usize = 32;

static ENGINE: OnceLock<Mutex<Searcher>> = OnceLock::new();
static INPUT: Mutex<Vec<u8>> = Mutex::new(Vec::new());
static OUTPUT: Mutex<String> = Mutex::new(String::new());

/// Room for `len` bytes of input.
#[no_mangle]
pub extern "C" fn reserve(len: usize) -> *mut u8 {
    let mut input = INPUT.lock().unwrap();
    *input = vec![0; len];
    input.as_mut_ptr()
}

/// Starts the engine with the network in the input. Returns whether it is valid.
#[no_mangle]
pub extern "C" fn load_net() -> bool {
    let bytes = std::mem::take(&mut *INPUT.lock().unwrap());
    match Network::from_bytes(&bytes) {
        Ok(net) => {
            let evaluator = Evaluator::Nnue(Arc::new(net));
            ENGINE.get_or_init(|| Mutex::new(Searcher::new(HASH_MB, evaluator)));
            true
        }
        Err(e) => {
            *OUTPUT.lock().unwrap() = play::error(&e);
            false
        }
    }
}

/// The question's name on the first line, then the game. Returns whether it
/// could be answered.
#[no_mangle]
pub extern "C" fn ask() -> bool {
    let text = String::from_utf8_lossy(&INPUT.lock().unwrap()).into_owned();
    let (question, body) = text.split_once('\n').unwrap_or((&text, ""));
    let answer = match (question, ENGINE.get()) {
        ("state", _) => play::state(body),
        (_, Some(engine)) => play::answer(question, body, engine),
        (_, None) => Err("the network is not loaded".into()),
    };
    let ok = answer.is_ok();
    *OUTPUT.lock().unwrap() = answer.unwrap_or_else(|e| play::error(&e));
    ok
}

#[no_mangle]
pub extern "C" fn answer_ptr() -> *const u8 {
    OUTPUT.lock().unwrap().as_ptr()
}

#[no_mangle]
pub extern "C" fn answer_len() -> usize {
    OUTPUT.lock().unwrap().len()
}
