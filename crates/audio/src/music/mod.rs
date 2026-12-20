//! Music generation models.
//!
//! Aligned with `mlx_audio/music/models/`. See
//! [`minimax_music3`][] for the MiniMax Music 3 port and
//! [`ace_step15`][] for the ACE-Step 1.5 Turbo port. [`ace_flash`][] holds
//! the ACE Music V1 Flash diffusion transformer and audio decoder.

pub mod ace_flash;
pub mod ace_step15;
pub mod minimax_music3;
