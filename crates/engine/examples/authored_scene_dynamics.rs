//! The authored-scene player with 2D dynamics: the same player as `authored_scene`, built with
//! the `dynamic-physics` feature. Studio and MCP export use it only for scenes with
//! `engine.rigid_body_2d` or `engine.joint_2d` and no destructibles, so every other export keeps
//! the player without the physics solver.
#[path = "authored_scene.rs"]
mod player;

fn main() {
    player::main();
}
