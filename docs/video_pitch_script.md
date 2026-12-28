# 3-Minute Demo & Pitch Video Script (For GITAM Hyderabad Leadership / CTO)

**How to record:**
1. Make sure `python web_ui.py` is running and open `http://127.0.0.1:8000` in your browser.
2. Start screen recording (OBS, Loom, or Windows Clipchamp / `Win + G`).
3. Start on the **Welcome Page**, then follow the 3-minute flow below.

---

### [0:00 – 0:45] The Pitch: Why On-Device AI for GITAM Hyderabad?
> "Hello [Vice-Chancellor / Dean / CTO], imagine thousands of B.Tech students at GITAM Hyderabad's Rudraram campus asking questions every week about attendance rules, B.Tech Honors eligibility, credit totals, or specific course syllabi.
>
> If you put a regular cloud AI chatbot on campus, three problems show up immediately: you pay recurring API fees for every single student question, internal university documents have to be sent to outside servers, and the tool stops working whenever classroom or hostel Wi-Fi slows down.
>
> What I'm showing today is an **offline campus assistant** that runs **100% locally on a standard laptop** using an open-source small language model under 4 billion parameters. That means zero internet required, zero ongoing API cost, and complete privacy—no university document ever leaves the device."

---

### [0:45 – 2:10] Live Demo on GITAM's 370-Page B.Tech CSE Syllabus
*(Start on the Welcome Page, click **"Open Search →"**, then run these 3 queries)*

1. **Everyday Student Rule (`Min attendance?` chip):**
   > "Let's test a question almost every first-year student asks: *'What is the minimum attendance percentage required for end-semester exams?'*
   >
   > In under a second, it gives a clear answer—**85%**—and right below under **Cited Passages**, it shows the exact quote from **Page 7** of GITAM's 370-page Regulations & Syllabus. Students and faculty don't have to trust the AI blindly; the proof is right there."

2. **Quick Search & Course Lookup (Open `Quick Search ▾`, click `BTech Honors CGPA` or search `19ECS234`):**
   > "Students can also open the Quick Search menu to filter by topic—like Curriculum, Courses, or Evaluation rules—or type a course code like `19ECS234` to jump straight to its credits and syllabus page."

3. **Safety / Out-of-Document Test (`Tuition fee (Trap)` chip):**
   > "Now here is the most important test for a university: what happens when a student asks something **not** in the syllabus, like *'What is the annual B.Tech CSE tuition fee at GITAM Hyderabad?'*
   >
   > Instead of making up a fake number, it flags **Not in Document** and replies: *'Not found in the document.'* On campus, refusing to guess is just as important as answering fast."

---

### [2:10 – 3:00] Measured Results & Campus Rollout Close
*(Briefly show `results/evaluation_report.md` and `data/india_private_universities_ai_score.csv`)*
> "We tested this assistant on 25 real GITAM questions—10 easy, 10 hard, and 5 questions intentionally missing from the PDF. By combining keyword matching with meaning-based search, accuracy improved from **60% to 72%**, wrong guesses on missing topics dropped to **0% (100% safe refusal)**, and average response time stayed at **half a second (0.53s)**—all using under **1.8 GB of memory** on an ordinary laptop.
>
> In week one, we can load GITAM Hyderabad's latest department handbooks, exam calendars, and hostel rules into this exact setup for a pilot batch—at zero per-student cloud cost. Thank you!"
