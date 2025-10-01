use std::sync::Arc;
use actix_web::{web, App, HttpServer, Responder, HttpResponse};
use ndarray::{ArrayD, IxDyn};
use serde::{Deserialize, Serialize};
use truston::client::triton_client::TritonRestClient;
use truston::client::io::InferInput;
use truston::utils::errors::TrustonError;
use truston::InferResults;

#[derive(Deserialize)]
struct InferenceRequest {
    input_ids: Vec<i64>,
    attention_mask: Vec<i64>,
}
#[derive(Serialize)]
struct InferenceResponse {
    message: String,
}

struct AppState {
    triton_client: Arc<TritonRestClient>,
}

async fn run_infer_logic(
    client: Arc<TritonRestClient>,
    input_ids_data: Vec<i64>,
    attention_mask_data: Vec<i64>,
) -> Result<InferResults, TrustonError> {
    let arr_ids = ArrayD::from_shape_vec(IxDyn(&[1, 128]), input_ids_data)
        .expect("failed reshape input_ids");
    let arr_attention_mask = ArrayD::from_shape_vec(IxDyn(&[1, 128]), attention_mask_data)
        .expect("failed reshape attention_mask");

    let input_ids = InferInput::from_ndarray("input_ids", arr_ids);
    let input_attention_mask = InferInput::from_ndarray("attention_mask", arr_attention_mask);
    let inputs = vec![input_ids, input_attention_mask];

    let result = client.infer(inputs, "hierarchical_clf").await;
    
    match result {
        Ok(res) => {
            return Ok(res);
        },
        Err(err) => {
            return Err(err);
        } 
    }
}

async fn infer_handler(
    data: web::Data<AppState>,
    item: web::Json<InferenceRequest>,
) -> impl Responder {
    let client = data.triton_client.clone();
 
    let input_ids = item.input_ids.clone();
    let attention_mask = item.attention_mask.clone();
    let result = run_infer_logic(client, input_ids, attention_mask).await;
    
    match result {
        // KASUS SUKSES (OK): Status 200 OK + Body JSON
        Ok(_infer_results) => {
            let response_body = InferenceResponse {
                message: "Inference success! Model responded with results.".to_string(),
            };            
            HttpResponse::Ok().json(response_body)
        },       
        Err(e) => {
            eprintln!("Triton Inference Error: {:?}", e);
            HttpResponse::InternalServerError().json(web::Json(
                serde_json::json!({
                    "error": "Triton Inference Failed",
                    "details": format!("{:?}", e),
                    "note": "Periksa koneksi ke Triton atau format input Anda"
                })
            ))
        }
    }
}

#[tokio::main]
async fn main() -> std::io::Result<()> {
    println!("🚀 Actix Web Server starting at http://127.0.0.1:8080");

    let my_client = Arc::new(TritonRestClient::new("http://localhost:50000"));

    HttpServer::new(move || {
        App::new()
            .app_data(web::Data::new(AppState {
                triton_client: my_client.clone(),
            }))
            .route("/infer", web::post().to(infer_handler))
    })
    .workers(10)
    .bind(("127.0.0.1", 8080))?
    .run()
    .await
}