import asyncio
import webbrowser
from flask import Flask, render_template, request, jsonify
from agents import FiqhAgent

app = Flask(__name__)

fiqh_agent = FiqhAgent()


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/fiqh', methods=['POST'])
def fiqh():
    """
    نقطة نهاية للأسئلة الفقهية (الصلاة، الوضوء، الطهارة، ...).
    تستخدم نفس مفتاح الواجهة (Groq API Key)، لكنها توجه السؤال إلى FiqhAgent.
    """
    data = request.get_json()
    question = data.get('question', '')
    api_key = data.get('api_key', '')

    if not question:
        return jsonify({'error': 'الرجاء إدخال السؤال الفقهي'}), 400

    try:
        answer = asyncio.run(fiqh_agent.analyze(question, api_key))
        return jsonify({'answer': answer})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    webbrowser.open('http://localhost:5000')
    app.run(debug=True, use_reloader=False)
