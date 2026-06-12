#!/bin/bash

# Exit on any error
set -e

echo "=== BookPensieve Environment Setup ==="

# 1. Check and install Tesseract OCR
if ! command -v tesseract &> /dev/null; then
    echo "Tesseract OCR could not be found. Installing..."
    # Assuming Debian/Ubuntu based OS
    if command -v apt-get &> /dev/null; then
        sudo apt-get update
        sudo apt-get install -y tesseract-ocr
    else
        echo "Error: apt-get not found. Please install tesseract-ocr manually for your OS."
        exit 1
    fi
else
    echo "Tesseract OCR is already installed."
fi

# 2. Check and install Ollama (Optional)
read -p "Do you want to check/install Ollama and default models? (y/N) " install_ollama
if [[ "$install_ollama" =~ ^[Yy]$ ]]; then
    if ! command -v ollama &> /dev/null; then
        echo "Ollama could not be found. Installing..."
        curl -fsSL https://ollama.com/install.sh | sh
    else
        echo "Ollama is already installed."
    fi

    # 3. Ensure Ollama service is running
    if ! curl -s http://localhost:11434/api/tags &> /dev/null; then
        echo "Ollama service is not running on localhost:11434."
        echo "Attempting to start Ollama in the background..."
        ollama serve > ollama_serve.log 2>&1 &
        
        # Wait for the service to be available
        echo "Waiting for Ollama to initialize..."
        sleep 5
        if ! curl -s http://localhost:11434/api/tags &> /dev/null; then
            echo "Error: Could not connect to the Ollama service. Please start it manually with 'ollama serve'."
            exit 1
        fi
    else
        echo "Ollama service is running."
    fi

    # 4. Pull required models
    echo "Checking required Ollama models..."

    pull_model_if_missing() {
        local model=$1
        local desc=$2
        if ollama list | grep -q "^${model}"; then
            echo "--> ${model} (${desc}) is already available locally."
        else
            echo "--> Pulling ${model} (${desc})..."
            ollama pull "$model"
        fi
    }

    pull_model_if_missing "nomic-embed-text" "Embedding Model"
    pull_model_if_missing "gemma4:e2b" "Generation Model"
else
    echo "Skipping Ollama setup. You can configure your custom LLM endpoint in the app."
fi

echo "=== Setup Complete ==="
echo "All dependencies and models are ready. You can now start BookPensieve with:"
echo "uv run app.py"
