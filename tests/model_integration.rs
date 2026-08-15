use rerank_local::{DeviceRequest, RerankRuntime};

#[test]
#[ignore = "requires RERANK_LOCAL_MODEL_DIR with local MiniLM safetensors"]
fn real_minilm_scores_and_ranks() {
    let model_dir = std::env::var("RERANK_LOCAL_MODEL_DIR")
        .expect("RERANK_LOCAL_MODEL_DIR must name a complete local model directory");
    let runtime = RerankRuntime::load(&model_dir, DeviceRequest::Cpu).unwrap();
    let documents = vec![
        "veterinary hospital for dogs and cats".to_owned(),
        "pizza restaurant".to_owned(),
        "pet vaccination clinic".to_owned(),
    ];
    let scores = runtime.score("best pet clinic", &documents).unwrap();
    assert_eq!(scores.len(), documents.len());
    assert!(scores.iter().all(|score| score.is_finite()));
    let ranked = runtime.rank("best pet clinic", &documents).unwrap();
    assert_eq!(ranked[0].0, 2);
    assert_eq!(ranked.last().unwrap().0, 1);
}
