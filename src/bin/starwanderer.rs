//! StarWanderer: Stardust with its learned move pruner built in and on.
//! Same commands and options as `stardust`; see `src/variant.rs`.
#[path = "../main.rs"]
mod app;

fn main() {
    stardust::variant::set_wanderer();
    app::main();
}
