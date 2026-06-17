#pip -q install transformers==4.40.2 torch
#run in python 3.10 or 3.11, not in 3.12 because of some issues with transformers library, also set venv and install 
from transformers import pipeline

# Load model
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

# Input text
text = """Artificial Intelligence (AI) is a rapidly evolving field of computer science 
focused on creating intelligent machines capable of performing tasks that typically 
require human intelligence. These tasks include learning, reasoning, problem-solving, 
understanding language, and perception.

AI has applications in various domains such as healthcare, finance, education, 
transportation, and entertainment. In healthcare, AI helps in disease diagnosis and 
drug discovery. In finance, it is used for fraud detection and algorithmic trading. 
Self-driving cars and recommendation systems are also powered by AI.

Machine learning and deep learning are important subfields of AI that allow systems 
to learn from data and improve over time. However, AI also raises ethical concerns 
such as data privacy, bias, and job displacement."""

print("Original:\n", text)

# 4 variants, s1 is default, s2 is more creative, s3 is more structured, s4 is more diverse
#s1 is enough for the task, but the others are just to show how different parameters work
s1 = summarizer(text, max_length=50, min_length=20, do_sample=False)
s2 = summarizer(text, max_length=50, min_length=20, do_sample=True)
s3 = summarizer(text, max_length=50, min_length=20, do_sample=False, num_beams=5)
s4 = summarizer(text, max_length=50, min_length=20, do_sample=True, top_k=50, top_p=0.9)

# Output
print("\nDefault:\n", s1[0]['summary_text'])
print("\nCreative:\n", s2[0]['summary_text'])
print("\nStructured:\n", s3[0]['summary_text'])
print("\nDiverse:\n", s4[0]['summary_text'])