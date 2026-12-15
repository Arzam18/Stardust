//! Which engine this binary is. Both share all the code:
//!
//! - **Stardust** (`stardust`): hand-written pruning only, never the learned
//!   move pruner. Fast and dependable, the one for bullet and for rating lists.
//! - **StarWanderer** (`starwanderer`): the learned move pruner only (`WorthMode`
//!   6): the hand-written move pruning (move count, futility, history and
//!   exchange pruning) is off and the model alone decides which moves are
//!   searched. The research variant. If the experiment fails, Stardust is
//!   unaffected.
use crate::search::Searcher;
use crate::worth::Worth;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

static WANDERER: AtomicBool = AtomicBool::new(false);

/// Makes this binary StarWanderer; called first thing by `starwanderer`.
pub fn set_wanderer() {
    WANDERER.store(true, Ordering::Relaxed);
}

pub fn is_wanderer() -> bool {
    WANDERER.load(Ordering::Relaxed)
}

/// The engine's name, as UCI reports it.
pub fn name() -> &'static str {
    if is_wanderer() {
        "StarWanderer"
    } else {
        "Stardust"
    }
}

/// StarWanderer's built-in move pruner (`nets/starwanderer.worth`).
pub fn builtin_pruner() -> Arc<Worth> {
    static PRUNER: OnceLock<Arc<Worth>> = OnceLock::new();
    PRUNER
        .get_or_init(|| {
            let bytes = include_bytes!("../nets/starwanderer.worth");
            Arc::new(Worth::from_bytes(bytes).expect("the built-in move pruner is valid"))
        })
        .clone()
}

/// The `WorthMode` a fresh search starts with.
pub fn default_worth_mode() -> u8 {
    if is_wanderer() {
        6
    } else {
        0
    }
}

/// Gives a searcher this variant's defaults: StarWanderer turns on its pruner.
pub fn apply(s: &mut Searcher) {
    if is_wanderer() {
        s.worth = Some(builtin_pruner());
        s.worth_mode = default_worth_mode();
    }
}
