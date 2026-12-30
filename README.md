# My AI Assistant

A local, document-aware AI chatbot built with **Streamlit**, **Hugging Face Transformers**, and **Retrieval-Augmented Generation (RAG)**. It supports general conversations and lets you upload PDF or TXT documents so you can ask questions about their contents.

The application runs a selected language model on your computer and uses semantic search to retrieve relevant passages from uploaded documents before generating an answer.

## Features

- **Chat interface:** Ask general questions through a Streamlit chat interface.
- **Document question answering:** Upload one or more PDF or TXT files and ask questions about their contents.
- **Semantic retrieval:** Uses sentence embeddings and cosine similarity to find relevant document passages.
- **Multiple local language models:** Choose from three supported instruction/chat models.
- **Conversation history:** Create, switch between, and delete conversations. Chat history is saved locally in `chat_history.json`.
- **Adjustable responses:** Change response creativity (temperature) and maximum answer length.
- **CPU/GPU support:** Uses a compatible NVIDIA GPU when CUDA is available; otherwise, runs on CPU.
- **Retrieved-source visibility:** Expand the retrieved passages to inspect the text and similarity scores used for document-based answers.

## Supported language models

Choose a model from the sidebar:

| Display name | Hugging Face model ID | Approximate download size shown in the app |
|---|---|---:|
| SmolLM2-135M (Fastest) | `HuggingFaceTB/SmolLM2-135M-Instruct` | 270 MB |
| Qwen2.5-0.5B (Smarter) | `Qwen/Qwen2.5-0.5B-Instruct` | 1 GB |
| TinyLlama-1.1B (Classic) | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | 2.2 GB |

Model files are downloaded from Hugging Face the first time a model is selected. Actual download sizes and performance may vary.

## How document question answering works

The application uses a Retrieval-Augmented Generation workflow:

1. **Upload:** Select one or more PDF or TXT documents in the sidebar.
2. **Extract:** Read text from the uploaded files.
3. **Split:** Divide the extracted text into overlapping chunks (1,000 characters per chunk, with 200 characters of overlap by default).
4. **Embed:** Convert each chunk into a vector using `sentence-transformers/all-MiniLM-L6-v2`.
5. **Retrieve:** Convert the user's question into an embedding and rank document chunks using cosine similarity.
6. **Generate:** Pass the most relevant passages to the selected language model as reference context.
7. **Answer:** Display the generated response and allow the user to inspect the retrieved passages.

The chat application requests up to three relevant chunks for each question. When document context is provided, the model is instructed to use the reference text and say when the answer cannot be found in the uploaded documents.

## Project structure

```text
.
├── app.py                 # Streamlit interface, chat history, and application flow
├── model_loader.py        # Loads language models and generates chatbot responses
├── rag.py                 # Text extraction, chunking, embeddings, and retrieval
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

`chat_history.json` is created locally when conversations are saved. It is not included in the source structure until the application creates it.

## Requirements

- Python 3.9 or later recommended
- Internet connection for the initial download of language-model and embedding-model files
- Sufficient RAM and disk space for the selected models
- Optional: a compatible NVIDIA GPU with a working CUDA-enabled PyTorch installation

The application can run on CPU, but response generation may be slower. The installed PyTorch build must support CUDA for GPU execution.

## Installation and setup

### 1. Clone the repository

```bash
git clone <YOUR-GITHUB-REPOSITORY-URL>
cd <YOUR-REPOSITORY-FOLDER>
```

Replace the placeholders with your repository URL and folder name.

### 2. Create a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks script activation, use Git Bash:

```bash
python -m venv .venv
source .venv/Scripts/activate
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements_rag.txt
```

### 4. Run the application

From the project directory, run:

```bash
streamlit run app.py
```

Streamlit will display a local address in the terminal and usually open the application in your browser.

## How to use

1. Start the application.
2. Select a language model from the sidebar.
3. To chat normally, enter a message in the chat input.
4. To ask questions about documents, upload one or more PDF or TXT files under **Knowledge base**.
5. Wait for the documents to be processed and indexed.
6. Ask a question about the uploaded content.
7. Open **View retrieved document passages** to inspect the passages selected for the answer.
8. Use the conversation controls to create a new chat, switch between chats, or delete conversations.

Use **Remove uploaded documents** to clear the currently selected documents and their in-session knowledge base.

## Configuration

The sidebar provides two response settings:

- **Creativity:** Controls the generation temperature. Lower values generally produce more focused responses; higher values allow more variation.
- **Maximum answer length:** Sets the maximum number of new tokens generated by the language model.

The RAG settings are currently defined in `rag.py`:

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Chunk size: `1000` characters
- Chunk overlap: `200` characters

The retrieval count is set to `top_k=3` in `app.py`.

## Data and privacy notes

- Uploaded document text and embeddings are held in the application's session state while the app is running; the code does not save the uploaded documents as a permanent knowledge base.
- Conversation messages are saved in the local `chat_history.json` file.
- Language-model and embedding-model files are downloaded from Hugging Face and cached by the relevant libraries.
- This project does not provide authentication or multi-user access controls. Do not expose the app publicly or upload confidential documents unless you have added appropriate security protections.
- Avoid committing `chat_history.json`, private documents, model files, or other sensitive data to a public repository.

## Limitations

- Only PDF and TXT uploads are accepted by the current interface.
- PDF processing extracts embedded text. Scanned PDFs that contain only page images may not produce usable text because OCR is not implemented.
- Retrieval is based on semantic similarity. A relevant passage may not always be retrieved, and similarity scores do not guarantee that an answer is correct.
- The language model may still produce inaccurate responses. Verify important information against the original documents.
- Model performance depends on the selected model and available hardware.
- The application currently uses an in-memory knowledge base for the uploaded documents; the documents need to be uploaded again in a new session.

## Technologies used

- [Python](https://www.python.org/)
- [Streamlit](https://streamlit.io/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [PyTorch](https://pytorch.org/)
- [Sentence Transformers](https://www.sbert.net/)
- [scikit-learn](https://scikit-learn.org/)
- [pypdf](https://pypdf.readthedocs.io/)

## Author

**Nikesh Shrestha**

---

If you find this project useful, feel free to ⭐ the repository.
