# rag-chatbot-poc

> Proof-of-concept hệ thống Retrieval-Augmented Generation (RAG) được xây dựng với LlamaIndex, Qdrant và OpenAI.

## Tính năng
Hệ thống nhận vào các tài liệu PDF tiếng Việt, dịch sang tiếng Anh, lập chỉ mục với tìm kiếm kết hợp (dense + sparse), và trả lời câu hỏi bằng ngôn ngữ tự nhiên. Bộ đánh giá tự động sử dụng DeepEval được tích hợp để đo chất lượng câu trả lời.

## Công nghệ
- **Ngôn ngữ**: Python
- **Thư viện chính**:
  - `OpenAI` – Xử lý embedding và tạo câu trả lời.
  - `Qdrant` – dóng vai trò như một database lưu trữ vector đã được embedding.
  - `LlamaIndex` – là mô hình LLM đóng vai trò chính trong hệ thống, bao gồm chunk tài liệu, đánh giá keyword, chấm điểm và tìm kiếm chunk cho câu trả lời chính xác nhất. Mô hình có thể chạy local nên đảm bảo tính bảo mật.
  - `DeepEval` - Đánh giá và chấm điểm lại mô hình.

## Các Quyết Định Thiết Kế
- **Tìm kiếm kết hợp (Hybrid Search)** — Kết hợp tìm kiếm vector dense (tương đồng ngữ nghĩa) với BM25 (khớp từ khóa), sau đó hợp nhất kết quả bằng `relative_score`, giúp cải thiện recall cho cả câu hỏi khái niệm lẫn truy vấn chính xác từng từ.
- **Dịch thuật trước khi lập chỉ mục** — Toàn bộ nội dung được dịch sang tiếng Anh trước khi embedding để không gian vector nhất quán, giúp câu hỏi bằng cả hai ngôn ngữ đều có thể khớp tốt.
- **Phân cấp node (Hierarchical Node Parsing)** — Chia thành hai cấp (512 / 128 token) cho phép retriever lấy cả node ngữ cảnh rộng lẫn node chi tiết nhỏ hơn, cải thiện độ chính xác.
- **Trích xuất metadata phong phú** — Mỗi node chứa tóm tắt, câu hỏi được tự sinh, và từ khóa, hỗ trợ việc tìm kiếm và re-ranking chính xác hơn.
- **Chia đoạn trước khi dịch** — Việc chia đoạn trước khi gọi API dịch giúp đảm bảo không vượt giới hạn context của `gpt-4o-mini` (giới hạn model: 4.096 token; giới hạn chunk đặt ở 1.500 token để an toàn).ShareContentPOC1_Base_RAG_system.ipynbipynbtest_1.py51 linespy
### Yêu cầu
- Python 3.8+
- Jupyter Notebook
