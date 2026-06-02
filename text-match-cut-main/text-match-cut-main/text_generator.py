import random
import base64
import os
import requests

from config import FALLBACK_CHAR_SET, MISTRAL_API_KEY

def generate_random_words(num_words):
    """Generates a string of random 'words' using only FALLBACK_CHAR_SET."""
    words = []
    for _ in range(num_words):
        length = random.randint(3, 8)
        word = ''.join(random.choice(FALLBACK_CHAR_SET.replace(" ", "")) for i in range(length))
        words.append(word)
    return " ".join(words)

def generate_random_text_snippet(highlighted_text, min_lines, max_lines):
    """Generates multiple lines of random text, ensuring MIN_LINES."""
    num_lines = random.randint(max(1, min_lines), max(min_lines, max_lines))
    highlight_line_index = random.randint(0, num_lines - 1)
    lines = []
    min_words_around = 2
    max_words_around = 6
    for i in range(num_lines):
        if i == highlight_line_index:
            words_before = generate_random_words(random.randint(min_words_around, max_words_around))
            words_after = generate_random_words(random.randint(min_words_around, max_words_around))
            lines.append(f"{words_before} {highlighted_text} {words_after}")
        else:
            lines.append(generate_random_words(random.randint(max_words_around, max_words_around * 2)))

    if len(lines) < min_lines:
        print(f"Warning: Random generator created only {len(lines)} lines (min: {min_lines}). This shouldn't happen.")
        return None, -1

    return lines, highlight_line_index

def generate_ai_text_snippet(client, model, highlighted_text, min_lines, max_lines):
    """Generates a text snippet using Mistral AI containing the highlighted text."""
    try:
        from mistralai import UserMessage
    except ImportError:
        return None, -1

    target_lines = random.randint(min_lines, max_lines)
    prompt = (
        f"Generate a text block of approximately {target_lines} distinct lines (aim for at least {min_lines}). "
        f"One of the lines MUST contain the exact phrase: '{highlighted_text}'. "
        f"The surrounding text should be thematically related to '{highlighted_text}' (e.g., fantasy, power, dragons, leadership). "
        f"Ensure the phrase '{highlighted_text}' fits naturally within its line. "
        f"Format the output ONLY as the text lines, each separated by a single newline character. Do not add any extra explanations or formatting."
    )

    try:
        messages = [UserMessage(content=prompt)]
        chat_response = client.chat.complete(model=model, messages=messages,
                                             temperature=0.5, max_tokens=300)
        content = chat_response.choices[0].message.content.strip()

        lines = [line for line in content.split('\n') if line.strip()]

        if len(lines) < min_lines:
            print(f"Warning: AI returned only {len(lines)} valid lines (minimum requested: {min_lines}). Retrying generation.")
            return None, -1

        highlight_line_index = -1
        for i, line in enumerate(lines):
            if highlighted_text in line:
                highlight_line_index = i
                break

        return lines, highlight_line_index
    except Exception as e:
        print(f"An unexpected error occurred during AI text generation: {e}")
        return None, -1

def generate_vision_text_snippet(api_provider, api_key, highlighted_text, min_lines, max_lines, image_path=None, ollama_model="llava"):
    """Generates contextually-aware text lines inspired by an uploaded image using Gemini, Mistral, or local Ollama."""
    target_lines = random.randint(min_lines, max_lines)
    
    prompt = (
        f"Generate a text block of approximately {target_lines} distinct lines (aim for at least {min_lines}).\n"
        f"One of the lines MUST contain the exact phrase: '{highlighted_text}'.\n"
        f"The surrounding text should be contextually and thematically related to the details, themes, mood, or subject matter of the provided image (if present), or the phrase itself.\n"
        f"Ensure that the phrase '{highlighted_text}' fits naturally within its line.\n"
        f"Format the output ONLY as raw text lines, each separated by a single newline character. Do NOT add any extra explanations, introductory text, headers, bullet points, or markdown formatting."
    )

    b64_data = None
    mime_type = "image/jpeg"
    if image_path and os.path.exists(image_path):
        try:
            filename = os.path.basename(image_path).lower()
            if filename.endswith(".png"):
                mime_type = "image/png"
            elif filename.endswith(".gif"):
                mime_type = "image/gif"
            elif filename.endswith(".webp"):
                mime_type = "image/webp"
                
            with open(image_path, "rb") as image_file:
                b64_data = base64.b64encode(image_file.read()).decode('utf-8')
        except Exception as e:
            print(f"Failed to read/encode image file: {e}")

    if api_provider == "gemini":
        active_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not active_key:
            print("Error: No Gemini API Key provided or found in environment.")
            return None, -1
            
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={active_key}"
        
        parts = [{"text": prompt}]
        if b64_data:
            parts.append({
                "inlineData": {
                    "mimeType": mime_type,
                    "data": b64_data
                }
            })
            
        payload = {"contents": [{"parts": parts}]}
        
        try:
            print("Sending request to Google Gemini API (gemini-2.5-flash)...")
            response = requests.post(url, json=payload, headers={"Content-Type": "application/json"}, timeout=30)
            if response.status_code != 200:
                print(f"Gemini API returned status {response.status_code}: {response.text}")
                return None, -1
                
            resp_json = response.json()
            text = resp_json['candidates'][0]['content']['parts'][0]['text'].strip()
            lines = [line.strip() for line in text.split('\n') if line.strip()]
            
            highlight_line_index = -1
            for i, line in enumerate(lines):
                if highlighted_text.lower() in line.lower():
                    if highlighted_text not in line:
                        start_idx = line.lower().index(highlighted_text.lower())
                        lines[i] = line[:start_idx] + highlighted_text + line[start_idx + len(highlighted_text):]
                    highlight_line_index = i
                    break
                    
            if highlight_line_index == -1:
                print(f"Warning: Gemini response didn't contain '{highlighted_text}'. Appending it to a middle line.")
                mid = len(lines) // 2
                lines[mid] = f"{lines[mid]} {highlighted_text}"
                highlight_line_index = mid
                
            return lines, highlight_line_index
            
        except Exception as e:
            print(f"Error calling Gemini Vision API: {e}")
            return None, -1

    elif api_provider == "mistral":
        active_key = api_key or MISTRAL_API_KEY
        if not active_key:
            print("Error: No Mistral API Key provided or found in environment.")
            return None, -1
            
        try:
            from mistralai import Mistral, UserMessage
            client = Mistral(api_key=active_key)
            
            model_name = "pixtral-12b-2409" if b64_data else "mistral-large-latest"
            
            content_list = [{"type": "text", "text": prompt}]
            if b64_data:
                content_list.append({
                    "type": "image_url",
                    "image_url": f"data:{mime_type};base64,{b64_data}"
                })
                
            messages = [UserMessage(content=content_list)]
            print(f"Sending request to Mistral AI ({model_name})...")
            chat_response = client.chat.complete(model=model_name, messages=messages, temperature=0.5, max_tokens=300)
            text = chat_response.choices[0].message.content.strip()
            
            lines = [line.strip() for line in text.split('\n') if line.strip()]
            
            highlight_line_index = -1
            for i, line in enumerate(lines):
                if highlighted_text.lower() in line.lower():
                    if highlighted_text not in line:
                        start_idx = line.lower().index(highlighted_text.lower())
                        lines[i] = line[:start_idx] + highlighted_text + line[start_idx + len(highlighted_text):]
                    highlight_line_index = i
                    break
                    
            if highlight_line_index == -1:
                mid = len(lines) // 2
                lines[mid] = f"{lines[mid]} {highlighted_text}"
                highlight_line_index = mid
                
            return lines, highlight_line_index
        except Exception as e:
            print(f"Error calling Mistral Vision API: {e}")
            return None, -1

    elif api_provider == "ollama":
        url = "http://localhost:11434/api/generate"
        payload = {
            "model": ollama_model,
            "prompt": prompt,
            "stream": False
        }
        if b64_data:
            payload["images"] = [b64_data]
            
        try:
            print(f"Sending request to Local Ollama ({ollama_model})...")
            response = requests.post(url, json=payload, timeout=45)
            if response.status_code != 200:
                print(f"Ollama returned status {response.status_code}: {response.text}")
                return None, -1
                
            resp_json = response.json()
            text = resp_json['response'].strip()
            lines = [line.strip() for line in text.split('\n') if line.strip()]
            
            highlight_line_index = -1
            for i, line in enumerate(lines):
                if highlighted_text.lower() in line.lower():
                    if highlighted_text not in line:
                        start_idx = line.lower().index(highlighted_text.lower())
                        lines[i] = line[:start_idx] + highlighted_text + line[start_idx + len(highlighted_text):]
                    highlight_line_index = i
                    break
                    
            if highlight_line_index == -1:
                print(f"Warning: Ollama response didn't contain '{highlighted_text}'. Appending it to a middle line.")
                mid = len(lines) // 2
                lines[mid] = f"{lines[mid]} {highlighted_text}"
                highlight_line_index = mid
                
            return lines, highlight_line_index
        except Exception as e:
            print(f"Error calling Local Ollama API: {e}. Ensure Ollama is running on http://localhost:11434")
            return None, -1

    return None, -1
