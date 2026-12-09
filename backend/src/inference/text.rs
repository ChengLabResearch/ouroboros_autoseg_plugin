//! The bundled CLIP tokenizer is shared by submission, the live token budget
//! and the SAM3 image encoder. Video sessions open the same asset in Candle.
use std::sync::LazyLock;

use serde::Serialize;
use tokenizers::{Encoding, Tokenizer};

use crate::{config::bundled_tokenizer_path, error::AppError};

static TOKENIZER: LazyLock<Result<Tokenizer, String>> = LazyLock::new(|| {
    let path = bundled_tokenizer_path();
    Tokenizer::from_file(&path).map_err(|e| {
        format!(
            "Cannot load bundled CLIP tokenizer at {}: {e}",
            path.display()
        )
    })
});

#[derive(Serialize)]
pub struct TokenBudget {
    pub tokens: usize,
    pub limit: usize,
}

fn encode(text: &str) -> Result<Encoding, AppError> {
    TOKENIZER
        .as_ref()
        .map_err(AppError::internal)?
        .encode(text, true)
        .map_err(|e| AppError::bad_request(format!("Cannot tokenize concept: {e}")))
}

fn budget(encoding: &Encoding) -> TokenBudget {
    let special = encoding.get_special_tokens_mask().iter().sum::<u32>() as usize;
    TokenBudget {
        tokens: encoding.len() - special,
        limit: sam3::config::TextConfig::default().context_length - special,
    }
}

pub fn count(text: &str) -> Result<TokenBudget, AppError> {
    Ok(budget(&encode(text)?))
}

pub fn checked_encoding(text: &str) -> Result<Encoding, AppError> {
    let encoding = encode(text)?;
    let TokenBudget { tokens, limit } = budget(&encoding);
    if tokens > limit {
        return Err(AppError::bad_request(format!(
            "Text concept uses {tokens} CLIP tokens. The limit is {limit}."
        )));
    }
    Ok(encoding)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_clip_counts_the_untruncated_concept_with_room_for_special_tokens() {
        let phrase = count("posterior salivary duct").unwrap();
        assert_eq!((phrase.tokens, phrase.limit), (5, 30));
        let within = "duct ".repeat(30);
        assert_eq!(checked_encoding(&within).unwrap().len(), 32);
        let over = format!("{within}duct");
        assert_eq!(count(&over).unwrap().tokens, 31);
        assert!(
            matches!(checked_encoding(&over), Err(AppError::BadRequest(message)) if message.contains("31") && message.contains("30"))
        );
    }
}
