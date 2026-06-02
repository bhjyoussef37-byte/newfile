import requests
from bs4 import BeautifulSoup
import re
import random

def extract_blocks_from_text(text, highlighted_text, block_size=7):
    """
    Extracts sentences containing the highlighted text from a raw text string
    and returns a list of padded text blocks.
    """
    # Split into sentences (basic regex for sentence splitting)
    # This regex splits by ., !, ? followed by whitespace, or newline
    raw_sentences = re.split(r'(?<=[.!?])\s+|\n+', text)
    
    sentences = [s.strip() for s in raw_sentences if len(s.strip()) > 10] # Filter very short strings

    highlighted_lower = highlighted_text.lower()
    matching_sentences_indices = []

    for idx, sentence in enumerate(sentences):
        if highlighted_lower in sentence.lower():
            matching_sentences_indices.append(idx)

    if not matching_sentences_indices:
        return None, f"Highlighted text '{highlighted_text}' not found in the text."

    text_blocks = []
    
    # Context lines size around the matching sentence
    half_block = max(1, block_size // 2)

    # To avoid generating too many similar blocks if the word appears many times, limit to 10 blocks
    if len(matching_sentences_indices) > 10:
        matching_sentences_indices = random.sample(matching_sentences_indices, 10)

    for match_idx in matching_sentences_indices:
        # Calculate start and end indices for context
        start_idx = max(0, match_idx - half_block)
        end_idx = min(len(sentences), match_idx + half_block + 1)
        
        # Adjust if we hit the boundaries
        if end_idx - start_idx < block_size:
            if start_idx == 0:
                end_idx = min(len(sentences), start_idx + block_size)
            elif end_idx == len(sentences):
                start_idx = max(0, end_idx - block_size)

        block_sentences = sentences[start_idx:end_idx]
        
        # Create block string
        block_text = "\n".join(block_sentences)
        text_blocks.append(block_text)

    return text_blocks, None


def scrape_text_blocks(url, highlighted_text, block_size=7):
    """
    Scrapes a URL, extracts sentences containing the highlighted text,
    and returns a list of text blocks (strings with newline characters).
    """
    try:
        # Use a generic User-Agent to avoid 403 Forbidden on some sites
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        return None, f"Failed to fetch URL: {e}"

    soup = BeautifulSoup(response.content, 'html.parser')

    # Remove script and style elements
    for script in soup(["script", "style", "nav", "header", "footer"]):
        script.extract()

    # Get all text
    text = soup.get_text(separator=' ')

    return extract_blocks_from_text(text, highlighted_text, block_size)
