# KPMG AI Research Intelligence Agent

Break Through Tech Fall AI Studio · KPMG Challenge

## Project Overview

Our team built a research assistant that helps consultants turn AI research papers into business insights. A user asks a question, and the assistant retrieves relevant passages from research PDFs and generates a concise answer with citations.

## Objectives

- Help users find relevant information across AI research papers.
- Translate technical findings into language a business audience can use.
- Include citations so users can check the sources behind an answer.

## Methodology

We extracted text from five research PDFs with PyMuPDF, split it into chunks, and generated embeddings with Sentence Transformers. We stored the embeddings in ChromaDB. For each question, the system retrieved up to five relevant chunks and passed them to Llama 3.2 through Ollama to generate an answer.

```mermaid
flowchart LR
    A[Research PDFs] --> B[Text chunks]
    B --> C[ChromaDB index]
    C --> D[Relevant passages]
    D --> E[Answer with citations]
```

## Results and Key Findings

The example notebook indexed 309 chunks from five research papers. In one demonstration, answer generation took 27.89 seconds for a question about the business benefits of AI model routing. This was a single timed example.

The notebook also shows why checking citations matters. Multiple chunks can come from the same paper, so retrieving five chunks may still produce an answer based on a narrow set of sources.


### Sample PDFs
The demo uses five research PDFs as its sample dataset. The notebook extracts text from these files, indexes it in ChromaDB, and retrieves relevant passages to answer sample business questions.

1. [Pandora's AI Model Routing Box](https://github.com/Break-Through-Tech/KPMG-1H-ai-research-intelligence-agent-for-business-insight-translation/blob/main/data/2608.20316v1_Pandora's%20AI%20Model%20Routing%20Box%20Efficient%20Allocation%20with%20Costly%20Value%20Estimation.pdf)
2. [AI4AI-Bench](https://github.com/Break-Through-Tech/KPMG-1H-ai-research-intelligence-agent-for-business-insight-translation/blob/main/data/2608.20318v1_AI4AI-Bench%20Benchmarking%20LLM%20Agents%20in%20Algorithmic%20Design%20for%20Recursive%20Self-Imp.pdf)
3. [Inducing Task Models from Computer-Use Traces](https://github.com/Break-Through-Tech/KPMG-1H-ai-research-intelligence-agent-for-business-insight-translation/blob/main/data/2608.20319v1_Inducing%20Task%20Models%20from%20Computer-Use%20Traces.pdf)
4. [An Agentic Approach for Active Data Collection](https://github.com/Break-Through-Tech/KPMG-1H-ai-research-intelligence-agent-for-business-insight-translation/blob/main/data/2608.20320v1_An%20Agentic%20Approach%20for%20Active%20Data%20Collection%2C%20Travel%20Behavior%20Modeling%2C%20and%20We.pdf)
5. [G-CARL: Grounded Checklist-Aligned Reward Learning](https://github.com/Break-Through-Tech/KPMG-1H-ai-research-intelligence-agent-for-business-insight-translation/blob/main/data/2608.20331v1_G-CARL%20Grounded%20Checklist-Aligned%20Reward%20Learning%20for%20Patient-Oriented%20Medical%20R.pdf)

### Demo Notebook

[Open the Jupyter notebook with example questions and outputs](https://github.com/Break-Through-Tech/KPMG-1H-ai-research-intelligence-agent-for-business-insight-translation/blob/main/notebooks/analysis.ipynb).


## Setup and Evaluation

### Run the demo locally

1. Clone or download this repository and open the project folder.
2. In your Python environment, install the notebook dependencies:
   `python -m pip install jupyter pymupdf sentence-transformers chromadb ollama`
3. Install and start Ollama, then download the model with
   `ollama pull llama3.2:3b`.
4. Start Jupyter with `jupyter notebook` from the project folder and open
   `notebooks/analysis.ipynb`. The five sample PDFs are already in `data/`.
5. Run the cells that parse the PDFs, create embeddings, and build the
   ChromaDB index. Then run the sample question cells. Run the cell that
   defines `question` and `results` before running the timing cell.

### Evaluate the demo

Try the sample question “What are the business benefits of AI model routing?”
Open the cited PDF pages and check whether they support the answer. Record
the answer-generation time and the model used so you can compare runs.


## Individual Contributions

**Eman Mirza** — I worked on PDF parsing, text chunking, and retrieval with ChromaDB. I integrated Ollama to generate answers from retrieved passages and tested the workflow with example business questions.

## Next Steps

- Build a benchmark of questions with expected source passages.
- Check whether each citation supports the claim it accompanies.
- Compare retrieval quality and response time across chunk sizes.
