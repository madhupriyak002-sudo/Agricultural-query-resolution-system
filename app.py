from flask import Flask, render_template, request
from transformers import pipeline

app = Flask(__name__)

# Better instruction-based model
generator = pipeline("text-generation", model="google/flan-t5-base")

@app.route("/", methods=["GET", "POST"])
def home():
    answer = None

    if request.method == "POST":
        user_query = request.form["query"]

        prompt = f"""
        You are an agricultural expert.
        Provide a clear, short, practical answer to the farmer's question.

        Question: {user_query}
        Answer:
        """

        response = generator(
            prompt,
            max_length=150,
            do_sample=True,
            temperature=0.6
        )

        answer = response[0]["generated_text"].replace(prompt, "").strip()

    return render_template("index.html", answer=answer)

if __name__ == "__main__":
    app.run(debug=True)