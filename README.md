# Actix + Truston Example

🚀 This is a sample **Actix Web server** that performs **ML inference** using the **Truston**.

It accepts JSON requests containing `input_ids` and `attention_mask`, sends them to a Triton Inference Server, and returns a JSON response.

---

## 📦 Requirements

- Rust (stable toolchain)
- Actix Web (`actix-web = "4"`)
- Tokio (`tokio = { version = "1", features = ["full"] }`)
- ndarray (`ndarray = "0.15"`)
- serde (`serde = { version = "1.0", features = ["derive"] }`)
- truston (Triton client crate)
- Triton Inference Server running at `localhost:50000` (adjust URL as needed)

---

## 🔧 Build

```bash
cargo build
```

---

## 🏃 Run Server
```bash
cargo run
```
Server will run at: http://127.0.0.1:8080

---

## 🔹 API Endpoint
```bash
POST /infer
Content-Type: application/json
```
request body
```json
{
    "input_ids": [0, 1, 2, ..., 127],
    "attention_mask": [1, 1, 1, ..., 1]
}
```