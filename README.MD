# Simple RAG

Tài liệu hướng dẫn kỹ thuật và ghi chú học tập cho dự án `simple-rag` — minh họa trọn vẹn luồng xử lý cốt lõi của một hệ thống **RAG (Retrieval-Augmented Generation)** bằng Python thuần.

## 1. Giới thiệu

### RAG là gì

**RAG (Retrieval-Augmented Generation — tạo sinh tăng cường bằng truy xuất)** là kỹ thuật kết hợp giữa việc tìm kiếm thông tin từ kho tài liệu riêng với khả năng tổng hợp câu trả lời của mô hình ngôn ngữ lớn (**LLM**). Thay vì để mô hình trả lời hoàn toàn dựa trên trí nhớ có sẵn, hệ thống sẽ truy xuất trước những đoạn văn bản liên quan nhất rồi cung cấp làm ngữ cảnh cho câu hỏi.

Cách tiếp cận này giống như việc đi thi được phép mang theo tài liệu tham khảo: hệ thống không cần học thuộc lòng toàn bộ dữ liệu mà chỉ cần lật nhanh đến đúng 2–3 đoạn chứa thông tin liên quan nhất trước khi tổng hợp câu trả lời.

```mermaid
flowchart LR
    A["1. documents.txt<br/>Văn bản thô (UTF-8)"] --> B["2. Chunker<br/>Tách dòng & lọc trống"]
    B --> C["3. Embedder<br/>Vector hóa 384 chiều"]
    C --> D["4. Retriever<br/>So khớp Cosine & Top-K"]
```

### Mục tiêu và cấu trúc dự án `simple-rag`

Dự án minh họa ba giai đoạn nền tảng đầu tiên của RAG: tách đoạn văn bản (**Chunking**), chuyển đổi ngữ nghĩa thành vector số (**Embedding**) và tìm kiếm theo độ tương đồng (**Retrieval**). Toàn bộ dự án chạy cục bộ trên RAM mà chưa cần cài đặt cơ sở dữ liệu vector phức tạp.

```text
simple-rag/
├── .venv/
├── data/
│   └── documents.txt
├── src/
│   ├── chunker.py
│   ├── embedder.py
│   ├── main.py
│   └── retriever.py
├── README.md
└── requirements.txt
```

| Đường dẫn tệp | Vai trò chính trong dự án |
| :--- | :--- |
| `data/documents.txt` | Chứa kho văn bản nguồn bằng tiếng Việt (8 câu mô tả Python, React, NestJS và PostgreSQL, ngăn cách bằng dòng trống). |
| `src/chunker.py` | Chứa hàm `chunk_text` dùng để cắt văn bản thành danh sách các đoạn ngắn và loại bỏ khoảng trắng hoặc dòng trống. |
| `src/embedder.py` | Định nghĩa lớp `Embedder` bọc mô hình `SentenceTransformer` để biến danh sách văn bản thành ma trận vector 384 chiều. |
| `src/retriever.py` | Định nghĩa lớp `Retriever` lưu trữ vector tài liệu và thực hiện tìm kiếm ngữ nghĩa theo câu hỏi đầu vào. |
| `src/main.py` | Điểm khởi chạy (entry point) ghép nối các module đọc file, chunking, embedding và truy xuất dữ liệu. |
| `requirements.txt` | Khai báo hai thư viện phụ thuộc cốt lõi là `sentence-transformers` và `numpy`. |

### Thiết lập môi trường và chạy dự án

Để tránh xung đột phiên bản thư viện giữa các dự án Python khác nhau trên máy, dự án sử dụng **Virtual Environment** (môi trường ảo `.venv`) tách biệt hoàn toàn với Python hệ thống:

```bash
# Tạo môi trường ảo
python3 -m venv .venv

# Kích hoạt trên Linux / macOS
source .venv/bin/activate

# Kích hoạt trên Windows
.venv\Scripts\activate

# Cài đặt thư viện phụ thuộc
pip install -r requirements.txt
```

Khi chạy mã nguồn, đứng từ thư mục gốc `simple-rag` và dùng cờ `-m`:

```bash
python -m src.main
```

> **Lưu ý:** Chạy bằng `python -m src.main` giúp Python nhận diện thư mục `src` là một package hợp lệ để các câu lệnh `from src.chunker import chunk_text` hoạt động chính xác mà không báo lỗi tìm không thấy module.

---

## 2. Nạp dữ liệu và Chunking

### Chunking là gì và tại sao cần cắt nhỏ văn bản

**Chunking** là bước chia nhỏ một tài liệu dài thành nhiều đoạn văn bản ngắn độc lập (gọi là các *chunk*) trước khi đem đi mã hóa thành vector. Bước này vừa giúp hệ thống tìm kiếm trỏ đúng vào đoạn chứa thông tin cần thiết, vừa giải quyết giới hạn kỹ thuật của mô hình Embedding.

Mỗi mô hình Embedding đều có giới hạn độ dài đầu vào tối đa (với `MiniLM-L12-v2` là khoảng 128–256 token). Nếu đưa thẳng một văn bản quá dài vào mô hình, phần nội dung vượt quá giới hạn sẽ bị cắt bỏ trước khi tạo vector, dẫn đến mất mát thông tin quan trọng.

### Cách hoạt động của hàm `chunk_text`

Trong `src/chunker.py`, hàm `chunk_text` nhận đầu vào là một chuỗi văn bản lớn (`str`) và trả về danh sách các chuỗi đã được làm sạch (`list[str]`) bằng cú pháp **List Comprehension**:

```python
def chunk_text(text: str) -> list[str]:
    chunks = [
        chunk.strip()
        for chunk in text.split("\n")
        if chunk.strip()
    ]

    return chunks
```

```mermaid
flowchart LR
    A["Chuỗi text thô<br/>' Dòng 1 \n\n  \nDòng 2'"] --> B["text.split('\n')<br/>Cắt theo dấu xuống dòng"]
    B --> C["if chunk.strip()<br/>Loại bỏ chuỗi rỗng ''"]
    C --> D["chunks: list[str]<br/>['Dòng 1', 'Dòng 2']"]
```

*   **Phương thức `text.split("\n")`:** Cắt chuỗi gốc thành một danh sách các chuỗi con tại mỗi vị trí xuống dòng (`\n`), đồng thời bỏ ký tự xuống dòng ra khỏi kết quả. Khi tệp có hai lần xuống dòng liên tiếp để tạo dòng trống, phương thức này sẽ sinh ra phần tử chuỗi rỗng `""` nằm xen giữa mảng.
*   **Biến tạm `chunk` trong vòng lặp:** Mặc dù `chunk.strip()` được viết ở dòng đầu tiên trong ngoặc vuông, thứ tự thực thi thực tế của Python luôn bắt đầu từ `for chunk in text.split("\n")`. Ở mỗi lượt lặp, Python tự động tạo ra biến tạm `chunk` để giữ giá trị chuỗi của dòng hiện tại (không phải chỉ số index), và tên biến này có thể đặt tùy ý miễn là đồng nhất ở cả ba vị trí.
*   **Phương thức `.strip()` và điều kiện lọc:** `.strip()` xóa toàn bộ khoảng trắng thừa, ký tự tab và ký tự xuống dòng ở hai đầu chuỗi mà không đụng đến khoảng trắng giữa các từ, đồng thời trả về chuỗi mới chứ không sửa chuỗi gốc. Biểu thức `if chunk.strip()` đóng vai trò bộ lọc: nếu một dòng chỉ chứa dấu cách hoặc là dòng trống, sau khi `.strip()` sẽ thành chuỗi rỗng `""` (được Python đánh giá là `False`) nên bị loại bỏ hoàn toàn.

Viết lại bằng vòng lặp `for` truyền thống để dễ thấy luồng chạy:

```python
chunks = []
for chunk in text.split("\n"):
    if chunk.strip():
        chunks.append(chunk.strip())
```

### Đọc tệp dữ liệu với `pathlib` trong `main.py`

Trước khi gọi `chunk_text`, `src/main.py` sử dụng thư viện chuẩn `pathlib` để định vị và đọc nội dung từ `data/documents.txt`. Cách nối đường dẫn bằng dấu `/` của `Path` hoạt động tương đương với `path.join(__dirname, '..', 'data', 'documents.txt')` trong Node.js.

```python
from pathlib import Path
from src.chunker import chunk_text

file_path = Path(__file__).parent.parent / "data" / "documents.txt"
text = file_path.read_text(encoding="utf-8")
documents = chunk_text(text)
```

Tham số `encoding="utf-8"` bắt buộc phải được khai báo rõ ràng để đọc đúng toàn bộ ký tự tiếng Việt có dấu trên mọi hệ điều hành. Với `documents.txt` gồm 8 dòng nội dung và 3 dòng trống ngăn cách, đầu ra `documents` là một danh sách sạch chứa đúng 8 chuỗi.

---

## 3. Biểu diễn văn bản với Embedding

### Embedding và Vector Dimension là gì

Máy tính không thể trực tiếp hiểu nghĩa của chữ viết mà chỉ tính toán được trên các con số. **Embedding** là quá trình dùng mô hình AI biến một đoạn văn bản thành một **vector** — hiểu trực quan là một mũi tên xuất phát từ gốc tọa độ chỉ đến một điểm xác định trong không gian nhiều chiều.

Trong không gian 3 chiều (3D), một điểm cần 3 con số tọa độ $(x, y, z)$ để định vị. Với mô hình `paraphrase-multilingual-MiniLM-L12-v2`, mỗi đoạn văn bản được mã hóa thành **1 vector duy nhất chứa đúng 384 con số thực**, tương ứng với không gian 384 chiều. Con số `384` này có thuật ngữ học thuật là **Embedding Dimension** (số chiều của vector, thường gặp trong code dưới tên `dim` hoặc `vector_size`).

*   **Một đoạn văn tương ứng một vector cố định:** Dù câu đầu vào chỉ ngắn 2 từ hay dài 50 từ, đầu ra của mô hình luôn cố định là 1 vector gồm đúng 384 con số đại diện cho toàn bộ ngữ nghĩa của đoạn đó. Đưa vào 8 đoạn văn bản sẽ sinh ra 8 vector riêng biệt.
*   **Ngữ nghĩa gần nhau thì hướng mũi tên gần nhau:** Con người không cần đọc từng con số thập phân lẻ như `0.04645877` để suy ra ý nghĩa. Giá trị của chúng nằm ở vị trí tương đối: hai câu có ý nghĩa tương đồng (kể cả khác ngôn ngữ vì đây là mô hình đa ngôn ngữ) sẽ tạo ra hai mũi tên chỉ gần về cùng một hướng trong không gian 384 chiều.
*   **Tính nhất quán khi lưu trữ:** Mỗi mô hình Embedding có một số chiều cố định khác nhau (ví dụ `MiniLM-L12-v2` là `384`, còn `text-embedding-3-small` của OpenAI là `1536`). Khi mở rộng sang Vector Database (như FAISS, Qdrant hay pgvector), bạn bắt buộc phải khai báo số chiều khớp chính xác với mô hình đang sử dụng.

### Kiến trúc lớp `Embedder` và đối chiếu với JavaScript

Tệp `src/embedder.py` đóng gói việc tải mô hình và mã hóa văn bản vào trong class `Embedder`:

```python
from sentence_transformers import SentenceTransformer

class Embedder:
    def __init__(self):
        self.model = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )

    def encode(self, texts: list[str]):
        return self.model.encode(
            texts,
            normalize_embeddings=True
        )
```

So sánh nhanh với cú pháp Class trong JavaScript:

| Khái niệm | Python | JavaScript |
| :--- | :--- | :--- |
| **Hàm khởi tạo** | `def __init__(self):` tự động chạy khi tạo đối tượng. | `constructor()` tự động chạy khi gọi từ khóa `new`. |
| **Tham chiếu đối tượng** | `self` bắt buộc phải khai báo làm tham số đầu tiên của mọi phương thức trong class. | `this` được cung cấp ngầm, không cần khai báo ở danh sách tham số. |
| **Khởi tạo instance** | `embedder = Embedder()` (không dùng từ khóa `new`). | `const embedder = new Embedder()`. |

> **Lưu ý hiệu năng:** Vì `SentenceTransformer(...)` nằm trong `__init__`, mỗi lần gọi `Embedder()` mô hình sẽ được nạp lại vào RAM một lần. Trong ứng dụng thực tế, chỉ nên khởi tạo `embedder = Embedder()` **một lần duy nhất** lúc khởi động rồi tái sử dụng `embedder.encode(...)`.

### Ý nghĩa của `.shape` và tham số `normalize_embeddings`

Hàm `encode(texts)` trả về một mảng hai chiều (ma trận) của NumPy. Khi in thuộc tính `.shape`, kết quả có dạng `(x, y)`:
*   **`x` (số hàng):** Số lượng đoạn văn bản truyền vào.
*   **`y` (số cột):** Số chiều vector cố định bằng `384`.

Ví dụ: mã hóa 3 câu cho shape `(3, 384)`, mã hóa 8 đoạn từ `documents.txt` cho shape `(8, 384)`. Khi in ra terminal, NumPy tự động ngắt dòng sau mỗi 4 số hoặc chèn dấu `...` để vừa màn hình, không làm thay đổi cấu trúc 1 hàng 384 số của từng vector.

Tham số `normalize_embeddings=True` chuẩn hóa độ dài (norm) của mọi vector đầu ra về đúng bằng `1`. Nhờ vậy, ở bước tìm kiếm phía sau, phép tính **Cosine Similarity** (độ tương đồng góc) rút gọn thành một phép nhân tích vô hướng (**Dot Product**) cực nhanh.

---

## 4. Tìm kiếm ngữ nghĩa với Retrieval

### Retrieval là gì

**Retrieval (truy xuất)** là công đoạn nhận câu hỏi từ người dùng, biến câu hỏi đó thành vector cùng không gian 384 chiều, rồi quét qua kho vector tài liệu để tìm ra **Top-K** đoạn có ý nghĩa gần nhất.

```python
import numpy as np

class Retriever:
    def __init__(self, embedder, documents):
        self.embedder = embedder
        self.documents = documents

        # Convert all documents into vectors
        self.vectors = embedder.encode(documents)

    def search(self, query: str, top_k: int = 3):
        # Convert query into vector
        query_vector = self.embedder.encode([query])[0]

        # Cosine similarity
        # Vectors are normalized, so dot product = cosine similarity
        scores = np.dot(self.vectors, query_vector)

        # Get indices sorted by descending similarity
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []

        for index in top_indices:
            results.append({
                "content": self.documents[index],
                "score": float(scores[index])
            })

        return results
```

```mermaid
flowchart LR
    A["Query đầu vào<br/>'Python dùng làm gì?'"] --> B["encode([query])[0]<br/>Shape (1, 384) -> (384,)"]
    B --> C["np.dot(vectors, query_vec)<br/>Nhân (8, 384) x (384,) -> 8 điểm"]
    C --> D["argsort()[::-1][:top_k]<br/>Xếp hạng & lấy Top-K"]
```

### Bóc vỏ mảng với `encode([query])[0]`

Vì hàm `encode` luôn nhận đầu vào là một danh sách chuỗi (`list[str]`), câu hỏi đơn `query` phải được bọc thành `[query]`. Kết quả của `self.embedder.encode([query])` là mảng hai chiều có shape `(1, 384)` — tức mảng ngoài chứa 1 phần tử duy nhất là mảng 384 số (`[[...]]`).

Ký hiệu `[0]` ở cuối dòng là cú pháp **truy xuất phần tử đầu tiên (index `0`)** giống hệt `array[0]` trong JavaScript, dùng để bóc bỏ lớp ngoặc vuông bọc ngoài:
*   Trước `[0]`: shape `(1, 384)` → `[[0.04, -0.01, ..., 0.02]]`
*   Sau `[0]`: shape `(384,)` → `[0.04, -0.01, ..., 0.02]`

### Tính độ tương đồng và xếp hạng Top-K

*   **Phép nhân tích vô hướng `np.dot`:** Lệnh `np.dot(self.vectors, query_vector)` nhân ma trận tài liệu kích thước `(8, 384)` với vector câu hỏi kích thước `(384,)`. Kết quả `scores` là mảng một chiều gồm 8 số thực trong khoảng `[-1, 1]` biểu thị độ tương đồng ngữ nghĩa với từng đoạn (càng gần `1` càng khớp).
*   **Sắp xếp và cắt lấy Top-K:** `np.argsort(scores)` trả về mảng các vị trí index đã sắp xếp theo thứ tự điểm tăng dần. `[::-1]` đảo ngược để đưa index điểm cao nhất lên đầu, sau đó `[:top_k]` cắt lấy đúng số lượng kết quả mong muốn (mặc định là `3`).
*   **Đóng gói kết quả:** Vòng lặp cuối duyệt qua `top_indices`, ánh xạ ngược về nội dung văn bản gốc từ `self.documents[index]` và ép kiểu điểm số sang `float` chuẩn của Python.

### Ghép nối và kiểm tra đối tượng trong `main.py`

Khi chạy `print(retriever)` trong `src/main.py`, terminal sẽ in ra dạng `<src.retriever.Retriever object at 0x...>`. Đây là cách hiển thị mặc định của Python đối với một instance chưa định nghĩa phương thức `__str__` (tương đương `[object Object]` bên JavaScript).

Để kiểm tra các thuộc tính bên trong đối tượng, dùng `print(retriever.__dict__)`. Để chạy trọn vẹn chức năng tìm kiếm trong `main.py`:

```python
retriever = Retriever(embedder, documents)
results = retriever.search("Python được dùng trong lĩnh vực nào?", top_k=3)

for item in results:
    print(f"[{item['score']:.4f}] {item['content']}")
```

---

## 5. Tóm tắt & Hướng mở rộng

Dự án `simple-rag` hoàn thiện trọn vẹn luồng truy xuất ngữ nghĩa cốt lõi trong chưa đầy 100 dòng Python: đọc tệp văn bản UTF-8 bằng `pathlib` → tách và làm sạch thành từng đoạn bằng `chunk_text` → mã hóa mỗi đoạn thành vector 384 chiều chuẩn hóa qua `Embedder` → dùng `Retriever` tính tích vô hướng `np.dot` để lấy ra Top-K đoạn khớp nhất.

Hai hướng mở rộng tiếp theo để hoàn thiện thành hệ thống RAG đầy đủ:
1.  **Tích hợp Vector Database:** Thay mảng NumPy lưu trên RAM bằng FAISS, Chroma, Qdrant hoặc pgvector khi kho tài liệu tăng lên hàng chục nghìn đoạn.
2.  **Tích hợp LLM (Generation):** Truyền danh sách `results` tìm được làm ngữ cảnh (context) vào prompt của một mô hình ngôn ngữ lớn (như Gemini hoặc GPT) để tổng hợp câu trả lời tự nhiên cho người dùng.