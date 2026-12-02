//! Published Daas cleaning, deliberately distinct from BEREL normalization version 3.
//! Frozen Python reference: `re.sub(r"<[^>]+>", " ", text)`, NFKC,
//! remove U+0591..U+05C7 inclusive, Python whitespace collapse, then quote replacement.
//! HTML entities are not unescaped; the maqaf is deleted, not replaced with a space.
use unicode_normalization::UnicodeNormalization;

pub(super) fn clean(text: &str) -> String {
    let mut no_tags = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find('<') {
        no_tags.push_str(&rest[..i]);
        // `+` in <[^>]+> means <> itself is NOT a match. A following '<' is
        // allowed in the class, so <<x> and <><x> follow Python's greedy search.
        match rest[i + 1..].find('>') {
            Some(j) if j > 0 => {
                no_tags.push(' ');
                rest = &rest[i + j + 2..];
            }
            None => {
                // No later '<' can begin a match either: each would need a
                // closing '>' in this same suffix. Copy it once instead of
                // searching it again for every unmatched '<' (quadratic).
                no_tags.push_str(&rest[i..]);
                rest = "";
                break;
            }
            _ => {
                no_tags.push('<');
                rest = &rest[i + 1..];
            }
        }
    }
    no_tags.push_str(rest);
    let mut out = String::with_capacity(no_tags.len());
    let mut whitespace = false;
    for c in no_tags.nfkc() {
        if ('\u{0591}'..='\u{05c7}').contains(&c) {
            continue;
        }
        if c.is_whitespace() || ('\u{001c}'..='\u{001f}').contains(&c) {
            whitespace = !out.is_empty();
            continue;
        }
        if whitespace {
            out.push(' ');
            whitespace = false;
        }
        out.push(match c {
            '״' => '"',
            '׳' => '\'',
            _ => c,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn frozen_python_goldens_cover_regex_unicode_entities_and_maqaf() {
        let cases: Vec<(String, String)> =
            serde_json::from_str(include_str!("../../tests/data/daas_clean_cases.json")).unwrap();
        for (input, expected) in cases {
            assert_eq!(super::clean(&input), expected, "{input:?}");
        }
    }

    #[test]
    fn unmatched_openers_preserve_the_entire_suffix() {
        let suffix = "<".repeat(1_048_576);
        let input = format!("<x>אָב<> {suffix}זַנָב״׳");
        assert_eq!(super::clean(&input), format!("אב<> {suffix}זנב\"'"));
    }

    #[test]
    fn exhaustive_tags_and_seeded_unicode_match_frozen_python() {
        use sha2::{Digest, Sha256};

        // Independently generated with Python's regex/NFKC reference, not the
        // old Rust implementation. Regenerate with tests/data/daas_clean_parity.py.
        let mut digest = Sha256::new();
        let mut check = |input: &str| {
            let output = super::clean(input);
            digest.update((output.len() as u64).to_le_bytes());
            digest.update(output.as_bytes());
        };
        const TAGS: &[char] = &['<', '>', 'א', ' ', '\u{05b0}'];
        for length in 0..=7u32 {
            for mut index in 0..TAGS.len().pow(length) {
                let mut input = String::new();
                for _ in 0..length {
                    input.push(TAGS[index % TAGS.len()]);
                    index /= TAGS.len();
                }
                check(&input);
            }
        }
        const UNICODE: &[char] = &[
            '<', '>', '/', 'a', 'א', 'ב', ' ', '\n', '\t', '\u{001c}', '\u{00a0}', '\u{202f}',
            '\u{200b}', '\u{feff}', '\u{05b0}', '\u{05be}', '״', '׳', '‘', '”', 'שׁ', 'ﭏ', 'Ａ',
            '１', '&', ';', '🙂',
        ];
        let mut state = 7u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state
        };
        for _ in 0..5_000 {
            let length = next() % 129;
            let input: String = (0..length)
                .map(|_| UNICODE[(next() % UNICODE.len() as u64) as usize])
                .collect();
            check(&input);
        }
        assert_eq!(
            format!("{:x}", digest.finalize()),
            "c54ec6b6d2139fcf5881d0edef27fa8645c4aa0bb1e44ffea986724ebcc08c26"
        );
    }
}
