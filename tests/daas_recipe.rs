use otzaria_semantic_search::semantic::recipe::{
    query_input, EmbeddingTextRecipe, TextNormalizationRecipe,
};

#[test]
fn daas_query_path_preserves_unmatched_tags_and_the_published_role() {
    let text = EmbeddingTextRecipe::from_version(3).unwrap();
    let norm = TextNormalizationRecipe::from_version(4).unwrap();
    let suffix = "<".repeat(1_048_576);
    let raw = format!("<b>ש״ס</b> ר׳ <> {suffix}זַנָב");
    let expected = format!("ש\"ס ר' <> {suffix}זנב");
    assert_eq!(norm.apply(&raw), expected);
    assert_eq!(
        query_input(text, norm, &raw).unwrap(),
        format!("query: {expected}")
    );
    assert!(query_input(text, norm, "<br> \u{05b0}").is_err());
    assert_eq!(query_input(text, norm, "<>").unwrap(), "query: <>");
}
