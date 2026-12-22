# Course: Multi-Agent RAG Systems from First Principles

`MultiRAG_course.pdf` (75 pages) explains the whole system for AI/ML students and for readers with a maths
background but no AI knowledge: learning, language models, embeddings, retrieval (BM25, RRF, MMR), RAG, agents,
then every component of the project (agents, prompts, knowledge base, search, quotas, reliability, scoring),
software engineering, the GUI, hardware, ethics, and projects to go further.

Rebuild from the LaTeX sources (Ubuntu: `sudo apt install texlive-latex-extra texlive-science latexmk`):

```bash
cd docs/course && latexmk -pdf main.tex
```
