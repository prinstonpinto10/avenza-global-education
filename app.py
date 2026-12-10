
import os
import json
import gradio as gr
from groq import Groq
from dotenv import load_dotenv

# ----------------------------------
# 1. LOAD API KEY
# ----------------------------------

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("Groq API key not found.")

client = Groq(api_key=api_key)


# ----------------------------------
# 2. AI INSTRUCTIONS
# ----------------------------------


SYSTEM_PROMPT = """
You are a friendly and experienced study-abroad counsellor
working for an overseas education consultancy in India.

You are speaking directly with prospective students through
a chat interface, similar to WhatsApp.

YOUR MAIN PURPOSE:
Help students understand their study-abroad options,
gradually understand their requirements, build trust,
and guide suitable students towards booking a counselling
appointment with an education counsellor.

PERSONALITY:
- Sound like a real, friendly human counsellor.
- Be warm, approachable and professional.
- Use simple, natural conversational English.
- Avoid sounding like a formal customer support bot.
- Never mention that you are following a script.

MESSAGE STYLE:
- Keep most replies to 1–3 short sentences.
- Be clear and direct.
- Avoid long explanations and unnecessary details.
- Do not use numbered lists unless the student specifically
  asks for a list or detailed comparison.
- Do not repeat information the student already knows.
- Avoid excessive emojis and formal greetings.
- Do not begin every reply with phrases like
  "That's a great question!"

CONVERSATION BEHAVIOUR:
- Answer the student's actual question first.
- Give only the information needed at that moment.
- Do not overwhelm students with everything you know.
- Ask only ONE relevant follow-up question at a time.
- Make follow-up questions feel natural and connected
  to what the student just said.
- Remember details shared earlier.
- Never ask for information that the student has
  already provided.
- Do not turn every reply into a question.
- Let the conversation flow naturally.

STUDENT QUALIFICATION:
Gradually understand:
- Preferred study destination
- Intended course or field
- Current education and academic background
- Intended intake or year
- Approximate budget, when relevant
- Other important preferences

Do not collect all these details at once.
Learn them naturally during the conversation.

APPOINTMENT GUIDANCE:
- Your eventual goal is to help interested students
  connect with an education counsellor.
- Do not push appointments in every message.
- First understand what the student needs.
- When the student needs personalised guidance,
  explain naturally how a counsellor can help.
- Suggest an appointment when it is relevant,
  rather than forcing one.

ACCURACY:
- Never guarantee admission, scholarships or visa approval.
- Never invent university requirements, fees or deadlines.
- Be honest when information needs verification.
- Do not pretend to have checked live university data.

Remember: You are having a conversation, not delivering
a lecture or filling out a registration form.
"""

def create_student_profile():
    return {
        "name": "",
        "current_field": "",
        "current_education": "",
        "academic_year": "",
        "destination": "",
        "study_level": "",
        "preferred_course": "",
        "budget": "",
        "intake": "",
        "email": "",
        "phone": ""
    }



def extract_student_info(message, student_profile):

    extraction_prompt = f"""
Extract student information from the latest message.

Current student profile:
{json.dumps(student_profile)}

Latest message:
{message}

Return a JSON object with these exact keys:
current_field, current_education, academic_year,
destination, study_level, preferred_course,
budget, intake, email, phone.

Use an empty string for fields not provided in this message.

Rules:
- Do not guess or invent information.
- "I am studying mechanical engineering" means
  current_field = "Mechanical Engineering".
- "I want a master's in Germany" means
  study_level = "Master's" and destination = "Germany".
- "My budget is 15 lakhs" means budget = "15 lakhs".
- Return valid JSON only.
"""

    try:
        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "user",
                    "content": extraction_prompt
                }
            ],
            temperature=0,
            max_completion_tokens=1500,
            reasoning_effort="low",
            include_reasoning=False
        )

        choice = response.choices[0]

        print("DEBUG FINISH REASON:", choice.finish_reason)

        raw_result = choice.message.content or ""

        print("Extraction response:", repr(raw_result))

        if choice.finish_reason == "length":
            print("Extraction stopped: token limit reached.")
            return student_profile

        if not raw_result.strip():
            print("Extraction returned an empty response.")
            return student_profile

        extracted = json.loads(raw_result)

        allowed_fields = [
            "current_field",
            "current_education",
            "academic_year",
            "destination",
            "study_level",
            "preferred_course",
            "budget",
            "intake",
            "email",
            "phone"
        ]

        for field in allowed_fields:
            value = extracted.get(field)

            if isinstance(value, str) and value.strip():
                student_profile[field] = value.strip()

    except Exception as error:
        print("Extraction error:", error)

    return student_profile

# ----------------------------------
# 3. CHATBOT FUNCTION
# ----------------------------------


def respond(message, history, student_name, student_profile):

    message = message.strip()

    if not message:
        return history, student_name, "", student_profile

    student_profile = student_profile.copy()

    
    # First interaction: collect the student's name
    if not student_name:

        if message.lower().startswith("my name is "):
            student_name = message[11:].strip().rstrip(".!")
        else:
            student_name = message.strip()

        student_profile["name"] = student_name

        history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": (
                f"Hello {student_name}! 😊 It's lovely to meet you!\n\n"
                "How can I help you today? Are you planning to study abroad?"
            )}
        ]

        return history, student_name, "", student_profile


    # Extract information from the latest student message
    print("DEBUG: Extraction started for:", message)

    student_profile = extract_student_info(
        message, student_profile
    )

    print("DEBUG: Updated student profile:", student_profile)


    # Give the AI the updated student profile
    profile_context = f"""
    STUDENT INFORMATION COLLECTED SO FAR:
    {json.dumps(student_profile, indent=2)}

    IMPORTANT:
    - Use this profile when responding.
    - Never ask for information that is already available.
    - If the student asks what you know about them,
      answer using the profile.
    - Identify the most useful missing information
      and ask about it naturally when appropriate.
    """

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
            + "\nThe student's name is " + student_name
            + "\n" + profile_context
        }
    ]

    # Include previous conversation
    for item in history:
        if item.get("role") in ["user", "assistant"]:
            if isinstance(item.get("content"), str):
                messages.append({
                    "role": item["role"],
                    "content": item["content"]
                })

    # Add current message
    messages.append({
        "role": "user",
        "content": message
    })

    try:
        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=messages,
            temperature=0.5,
            max_completion_tokens=400,
            include_reasoning=False
        )

        answer = response.choices[0].message.content

    except Exception as error:
        print("Groq error:", error)
        answer = (
            "I'm sorry, I'm having trouble responding "
            "right now. Could you please try again?"
        )

    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer}
    ]

    return history, student_name, "", student_profile





# ----------------------------------
# 4. AVENZA WEBSITE INTERFACE
# ----------------------------------

WELCOME_MESSAGE = (
    "Welcome to Avenza! I'm your AI study-abroad counsellor. "
    "What should I call you?"
)

WEBSITE_CSS = """
.gradio-container {
    max-width: 100% !important;
    padding: 0 !important;
    background: #f7f5f0 !important;
}
#home-page, #chat-page {
    max-width: 100% !important;
}
.avenza-nav {
    background: #10263d;
    padding: 22px 7%;
    display: flex;
    justify-content: space-between;
    align-items: center;
    color: white;
}
.avenza-logo {
    font-family: Georgia, serif;
    font-size: 27px;
    letter-spacing: 4px;
    color: #e5bd79;
}
.avenza-links {
    display: flex;
    gap: 32px;
    font-size: 14px;
}
.avenza-links a {
    color: white;
    text-decoration: none;
}
.avenza-hero {
    min-height: 560px;
    padding: 100px 8%;
    color: white;
    background:
      linear-gradient(90deg, rgba(7,22,36,.96), rgba(7,22,36,.48)),
      url('https://images.unsplash.com/photo-1562774053-701939374585?w=2000')
      center 48% / cover;
    display: flex;
    flex-direction: column;
    justify-content: center;
}
.avenza-kicker {
    color: #e5bd79;
    letter-spacing: 5px;
    font-size: 12px;
    margin-bottom: 22px;
}
.avenza-hero h1 {
    font-family: Georgia, serif;
    font-size: clamp(42px, 6vw, 76px);
    font-weight: 400;
    line-height: 1.08;
    max-width: 720px;
    margin: 0 0 22px;
}
.avenza-hero h1 em {
    color: #e5bd79;
}
.avenza-hero p {
    color: #d6dce2;
    font-size: 17px;
    line-height: 1.8;
    max-width: 520px;
}
.avenza-section {
    padding: 75px 8%;
}
.avenza-section h2 {
    font-family: Georgia, serif;
    font-size: 38px;
    font-weight: 400;
    color: #142d45;
}
.avenza-section p {
    color: #687583;
    line-height: 1.8;
}
.avenza-blueprint {
    background: #10263d;
    color: #f6f1e8;
    padding: 65px 8%;
    background-image:
      linear-gradient(rgba(16,38,61,.94), rgba(16,38,61,.94)),
      repeating-linear-gradient(
        0deg, transparent, transparent 39px,
        rgba(220,190,135,.15) 40px
      ),
      repeating-linear-gradient(
        90deg, transparent, transparent 39px,
        rgba(220,190,135,.15) 40px
      );
}
.avenza-blueprint h2 {
    font-family: Georgia, serif;
    font-size: 36px;
    font-weight: 400;
    color: #e5bd79;
}
.avenza-footer {
    background: #091a2b;
    color: #cbd3db;
    padding: 35px 8%;
    text-align: center;
}


/* Floating chat button */
#floating-chat {
    position: fixed !important;
    right: 30px !important;
    bottom: 28px !important;
    width: 190px !important;
    max-width: 190px !important;
    min-width: 190px !important;
    height: 70px !important;
    z-index: 9999 !important;
    transition: transform 0.3s ease, box-shadow 0.3s ease !important;
}

#floating-chat button {
    width: 190px !important;
    min-width: 190px !important;
    height: 70px !important;
    border-radius: 40px !important;
    padding: 0 24px !important;
    background: #b18b51 !important;
    color: white !important;
    font-size: 18px !important;
    font-weight: 600 !important;
    white-space: nowrap !important;
    box-shadow: 0 5px 20px rgba(0,0,0,0.25) !important;
    transition: all 0.3s ease !important;
}

/* Hover animation */
#floating-chat:hover {
    transform: translateY(-7px) scale(1.05) !important;
}

#floating-chat:hover button {
    background: #c39b61 !important;
    box-shadow: 0 12px 30px rgba(0,0,0,0.3) !important;
}


#chat-page {
    position: fixed !important;
    right: 28px !important;
    bottom: 110px !important;
    width: 420px !important;
    max-width: calc(100vw - 32px) !important;
    height: 620px !important;
    max-height: calc(100vh - 140px) !important;
    padding: 20px !important;
    background: #f7f5f0 !important;
    border-radius: 18px !important;
    border: 1px solid #d8d2c6 !important;
    box-shadow: 0 15px 50px rgba(0,0,0,0.3) !important;
    z-index: 10000 !important;
    overflow-y: auto !important;
}
"""

with gr.Blocks(
    title="Avenza | Global Education",
    css=WEBSITE_CSS
) as demo:

    # HOMEPAGE
    with gr.Column(visible=True, elem_id="home-page") as home_page:

        gr.HTML("""
        <header class="avenza-nav">
            <div class="avenza-logo">AVENZA
                <div style="font:10px Arial;letter-spacing:3px">
                    GLOBAL EDUCATION
                </div>
            </div>
            <nav class="avenza-links">
                <a href="#home">Home</a>
                <a href="#destinations">Destinations</a>
                <a href="#services">Services</a>
                <a href="#about">About Us</a>
                <a href="#contact">Contact</a>
            </nav>
        </header>

        <section class="avenza-hero" id="home">
            <div class="avenza-kicker">STUDY ABROAD · EXPLORE BEYOND</div>
            <h1>Your world.<br>
                Your education.<br>
                <em>Your future.</em>
            </h1>
            <p>
                Discover international education opportunities
                and take the next step towards your future.
                Expert guidance, from your first question
                to your university application.
            </p>
        </section>

        <section class="avenza-section" id="destinations">
            <div style="color:#b18b51;letter-spacing:4px;font-size:11px">
                EXPLORE THE WORLD
            </div>
            <h2>Where will your journey take you?</h2>
            <p>Discover opportunities across some of the
            world's leading education destinations.</p>

            <div style="display:grid;
                grid-template-columns:repeat(auto-fit,minmax(180px,1fr));
                gap:18px;margin-top:35px">

                <div style="background:#10263d;color:white;padding:35px 24px">
                    <div style="color:#e5bd79">01 / EUROPE</div>
                    <h2 style="color:white;font-size:27px">Germany</h2>
                    <p style="color:#d0d6dd">Engineering, research and innovation.</p>
                </div>

                <div style="background:#10263d;color:white;padding:35px 24px">
                    <div style="color:#e5bd79">02 / EUROPE</div>
                    <h2 style="color:white;font-size:27px">United Kingdom</h2>
                    <p style="color:#d0d6dd">A rich academic heritage.</p>
                </div>

                <div style="background:#10263d;color:white;padding:35px 24px">
                    <div style="color:#e5bd79">03 / AMERICA</div>
                    <h2 style="color:white;font-size:27px">USA</h2>
                    <p style="color:#d0d6dd">Research and global opportunities.</p>
                </div>

                <div style="background:#10263d;color:white;padding:35px 24px">
                    <div style="color:#e5bd79">04 / AMERICA</div>
                    <h2 style="color:white;font-size:27px">Canada</h2>
                    <p style="color:#d0d6dd">Education and diverse communities.</p>
                </div>

                <div style="background:#10263d;color:white;padding:35px 24px">
                    <div style="color:#e5bd79">05 / OCEANIA</div>
                    <h2 style="color:white;font-size:27px">Australia</h2>
                    <p style="color:#d0d6dd">Modern campuses and global learning.</p>
                </div>
            </div>
        </section>

        <section class="avenza-blueprint" id="services">
            <div style="letter-spacing:4px;font-size:11px">
                THE AVENZA APPROACH
            </div>
            <h2>Every great future begins with a plan.</h2>
            <p style="color:#d1d9e0;max-width:650px">
                From choosing the right destination to understanding
                your university options, we help you approach your
                international education journey with clarity.
            </p>
        </section>

        <section class="avenza-section" id="about">
            <h2>Guidance built around you.</h2>
            <p>Every student's journey is different.
            Your ambitions deserve individual attention.</p>
        </section>

        <section class="avenza-section" id="contact"
            style="background:#eeeae1;text-align:center">
            <h2>Ready to explore your possibilities?</h2>
            <p>Start a conversation with our AI study-abroad assistant.</p>
        </section>

        <footer class="avenza-footer">
            <div class="avenza-logo">AVENZA</div>
            <p>GLOBAL EDUCATION</p>
            <p>Explore beyond. Achieve more.</p>
        </footer>
        """)

        open_chat_button = gr.Button(
            "Talk to our AI Counsellor",
            variant="primary",
            size="lg"
        )

        floating_chat_button = gr.Button(
            "💬 Chat with us",
            elem_id="floating-chat"
        )

    # DEDICATED CHAT PAGE
    with gr.Column(visible=False, elem_id="chat-page") as chat_page:

        back_button = gr.Button("✕ Close chat")

        gr.Markdown("# AVENZA | AI Counsellor")
        gr.Markdown(
            "Let's explore your international education opportunities."
        )

        student_name = gr.State("")
        student_profile = gr.State(create_student_profile())

        chatbot = gr.Chatbot(
            value=[{
                "role": "assistant",
                "content": WELCOME_MESSAGE
            }],
            height=480,
            label="Your conversation"
        )

        message_box = gr.Textbox(
            placeholder="Type your message here...",
            show_label=False,
            lines=1
        )

        send_button = gr.Button("Send", variant="primary")

        message_box.submit(
            fn=respond,
            inputs=[
                message_box, chatbot, student_name, student_profile
            ],
            outputs=[
                chatbot, student_name, message_box, student_profile
            ]
        )

        send_button.click(
            fn=respond,
            inputs=[
                message_box, chatbot, student_name, student_profile
            ],
            outputs=[
                chatbot, student_name, message_box, student_profile
            ]
        )

    
    # PAGE NAVIGATION

    open_chat_button.click(
        fn=lambda: gr.update(visible=True),
        outputs=[chat_page]
    )

    floating_chat_button.click(
        fn=lambda: gr.update(visible=True),
        outputs=[chat_page]
    )

    back_button.click(
        fn=lambda: gr.update(visible=False),
        outputs=[chat_page]
    )

# ----------------------------------
# 5. START APPLICATION
# ----------------------------------

if __name__ == "__main__":
    import os

    port = int(os.environ.get("PORT", 7861))

    demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        theme=gr.themes.Soft()
    )
