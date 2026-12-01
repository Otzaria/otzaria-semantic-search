//! Published Daas cleaning, deliberately distinct from BEREL normalization version 3.
//! Frozen Python reference: re.sub(r"<[^>]+>", " ", text), NFKC,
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
}
