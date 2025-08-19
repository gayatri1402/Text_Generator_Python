from flask import Flask, request, render_template
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# --- 1. Initialize the Flask App (This must come first!) ---
app = Flask(__name__)

# --- 2. Load the Pre-trained GPT-2 Model and Tokenizer ---
# It's best to load the model once when the app starts
try:
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    model = GPT2LMHeadModel.from_pretrained('gpt2')
    # Set the padding token if it's not already set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("Model and Tokenizer loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    tokenizer = None

# --- 3. Define the Routes ---

@app.route('/')
def home():
    """Renders the main page with the input form."""
    return render_template('index.html')

@app.route('/generate', methods=['POST'])
def generate():
    """Handles the text generation request."""
    if model is None or tokenizer is None:
        return "Error: Model not loaded. Please check the server logs."

    # Get the user's prompt from the form
    prompt_text = request.form['prompt']
    
    # Encode the prompt
    input_ids = tokenizer.encode(prompt_text, return_tensors='pt')
    
    # Generate text using the model with parameters to prevent repetition
    output = model.generate(
        input_ids,
        max_length=200,
        temperature=0.85,
        top_k=50,
        top_p=0.95,
        no_repeat_ngram_size=2,  # Prevent repeating phrases
        num_return_sequences=1,
        pad_token_id=tokenizer.eos_token_id
    )
    
    # Decode the generated text
    generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
    
    # Render the page again with the results
    return render_template('index.html', generated_text=generated_text, prompt=prompt_text)

# --- 4. Run the App ---
if __name__ == '__main__':
    app.run(debug=True)
