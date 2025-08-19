import torch
print(torch.__version__)

from transformers import GPT2LMHeadModel, GPT2Tokenizer

class TextGenerator:
    def __init__(self, model_name='gpt2'):
        """
        Initializes the text generator with a pre-trained GPT-2 model.
        """
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        self.model = GPT2LMHeadModel.from_pretrained(model_name)
        # Use GPU if available
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model.to(self.device)

    def generate_text(self, prompt, max_length=100):
        """
        Generates text based on an input prompt.
        """
        try:
            # Encode the prompt into tokens
            inputs = self.tokenizer(prompt, return_tensors="pt")
            input_ids = inputs["input_ids"].to(self.device)
            attention_mask = inputs["attention_mask"].to(self.device)

            # Generate text
            with torch.no_grad():
                output_sequences = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_length=max_length,
                    pad_token_id=self.tokenizer.eos_token_id,
                    do_sample=True,  # Enables sampling for more creative text
                    top_k=50
                )
            
            # Decode the generated tokens back into text
            generated_text = self.tokenizer.decode(output_sequences[0], skip_special_tokens=True)
            return generated_text
        except Exception as e:
            print(f"Error during text generation: {str(e)}")
            return prompt

# --- How to use the TextGenerator ---
if __name__ == '__main__':
    # Create an instance of the generator
    generator = TextGenerator()

    # Define a prompt
    prompt = "The future of artificial intelligence will"

    # Generate text
    generated_text = generator.generate_text(prompt, max_length=150)

    # Print the result
    print("--- Generated Text ---")
    print(generated_text)
