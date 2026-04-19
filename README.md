# BioAI Setup Guide

BioAI is a genomics research assistant web application that connects to the NCBI E-utilities API and uses Claude 3.5 Sonnet to explain molecular biology concepts.

## Requirements

- Python 3.10+ (compatible up through 3.14)
- An Anthropic API Key

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Configure environment variables:
Copy `.env.example` to `.env` and fill in your Anthropic API Key.
```bash
cp .env.example .env
```
*(Optional)* Add an NCBI API key to increase your rate limits with the NCBI E-utilities.

3. Start the backend Server:
```bash
python main.py
```

4. Launch the application:
Simply open `index.html` in your web browser! No bundlers, npm, or build steps required.

## Features
- Fetches live NCBI Gene and mRNA data.
- DNA Translation & Codon Analysis.
- DNA Mutation Analysis.
- Markdown rendering, no-auth access.
