use chess::MoveGen;

pub const POLICY_SIZE: usize = 64 * 64 + 4 * 8 * 8; // 64 src * dest squares, 4 promotion options over 8 src files and 8 dest files

pub fn create_policy_mask(board: &chess::Board) -> [bool; POLICY_SIZE] {
    let mut policy_vector = [true; POLICY_SIZE]; //Masks in burn are reversed. Mask will change all values where policy mask tensor is true 
    let move_gen = MoveGen::new_legal(board);
    for m in move_gen {
        let move_idx = move_to_policy_index(&m);
        policy_vector[move_idx] = false;
    }
    policy_vector
}

pub fn move_to_policy_index(m: &chess::ChessMove) -> usize {
    let src = m.get_source();
    let dest = m.get_dest();
    match m.get_promotion() {
        Some(promotion) => {
            let piece_offset = match promotion {
                chess::Piece::Queen => 0,
                chess::Piece::Rook => 1,
                chess::Piece::Bishop => 2,
                chess::Piece::Knight => 3,
                _ => return 64 * 64 + 4 * 8 * 8 - 1, // Invalid promotion
            };
            piece_offset + 4 * src.get_file() as usize + 4 * 8 * dest.get_file() as usize + 64 * 64 - 1
        }
        None => src.get_file() as usize + src.get_rank() as usize * 8 + dest.get_file() as usize * 64 + dest.get_rank() as usize * 8 * 64,
    }
}