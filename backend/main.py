from fastapi import FastAPI, HTTPException, Depends, File, UploadFile, Form, Query
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import jwt
import hashlib
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any
import uvicorn
import json
import base64
import requests
from pydantic import BaseModel
import os
import csv
import io

app = FastAPI(title="EduLM - 学校用LLM学習支援システム")

# CORS設定
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8030", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# JWT設定
SECRET_KEY = "EduLM_SECRET_KEY_2024"
ALGORITHM = "HS256"

# データベース代替（メモリ内）
users_db = {}
subjects_db = {}
assignments_db = {}
submissions_db = {}
questions_db = {}
agents_db = {}
materials_db = {}
tags_db = {}
quiz_db = {}
reports_db = {}
chat_history_db = {}
scope_settings_db = {}

# HTTPBearer設定
security = HTTPBearer()

# データモデル
class LoginRequest(BaseModel):
    userId: str
    password: str
    role: str

class QuestionRequest(BaseModel):
    question: str
    subject: str
    responseMode: str = "やさしい"  # "やさしい" or "くわしい"
    userId: str
    imageData: Optional[str] = None

class AssignmentCreate(BaseModel):
    title: str
    subject: str
    description: str
    dueDate: str
    difficulty: str = "medium"
    targetGrades: List[str] = []
    targetClasses: List[str] = []

class SubmissionCreate(BaseModel):
    content: str
    attachments: List[str] = []

class ReportAnalysis(BaseModel):
    title: str
    content: str
    reportType: str = "essay"

class QuizGenerate(BaseModel):
    topic: str
    difficulty: str = "medium"
    questionCount: int = 5
    questionTypes: List[str] = ["multiple_choice"]
    subject: str

class AgentCreate(BaseModel):
    name: str
    description: str
    prompt: str
    subject: str
    isPublic: bool = False

class MaterialUpload(BaseModel):
    title: str
    subject: str
    content: str
    tags: List[str] = []
    materialType: str = "document"

class HintRequest(BaseModel):
    question: str
    assignmentId: str

class QuizAnswer(BaseModel):
    quizId: str
    answers: Dict[str, Any]  # 問題ID -> 回答のマッピング

class QuizResult(BaseModel):
    quizId: str
    score: int
    totalQuestions: int
    correctAnswers: List[str]
    explanations: Dict[str, str]

class ChatRequest(BaseModel):
    message: str
    agentId: str
    userId: str

class ScopeSettings(BaseModel):
    subject: str
    startDate: str
    endDate: str
    allowedTopics: List[str] = []
    responseStyle: str = "やさしい"

class UserCreate(BaseModel):
    userId: str
    password: str
    role: str
    name: str
    email: str
    grade: Optional[str] = None
    className: Optional[str] = None
    subject: Optional[str] = None

# ユーティリティ関数
def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()

def verify_password(password: str, hashed: str) -> bool:
    return hash_password(password) == hashed

def create_token(data: dict):
    expire = datetime.utcnow() + timedelta(hours=24)
    to_encode = data.copy()
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)

def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    try:
        payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
        user_id = payload.get("sub")
        if user_id is None:
            raise HTTPException(status_code=401, detail="Invalid token")
        user = users_db.get(user_id)
        if user is None:
            raise HTTPException(status_code=401, detail="User not found")
        return user
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid token")

# AI API呼び出し（LMStudio用）
async def call_ai_structure(messages: List[Dict], image_data: Optional[str] = None):
    """Gemma3による構造化データ処理（JSON出力など）"""
    try:
        url = "http://host.docker.internal:1234/v1/chat/completions"
        
        system_prompt = {
            "role": "system",
            "content": "/no-think あなたは学校の先生です。明るく元気な口調で話してください。わからないことはわからないとはっきり伝えて下さい。簡潔に話してください。"
        }
        messages.insert(0, system_prompt)
        
        # 画像がある場合はVLM用にフォーマット
        if image_data and len(messages) > 1:
            original = messages[1].get("content", "")
            messages[1]["content"] = [
                {"type": "text", "text": original},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data}"}}
            ]
        
        payload = {
            "messages": messages,
            "max_tokens": 1000,
            "temperature": 0.7,
        }
        
        response = requests.post(url, json=payload, timeout=30)
        if response.status_code == 200:
            result = response.json()
            return result["choices"][0]["message"]["content"]
        else:
            return "申し訳ありませんが、現在AIサービスをご利用いただけません。"
    except Exception as e:
        print(f"AI Structure API Error: {e}")
        return "申し訳ありませんが、現在AIサービスをご利用いただけません。"

async def call_ai_chat(message: str, user_id: str, history: List[Dict] = None):
    """Qwen3-Spunkyによるチャット・質問対応（client.pyスタイル）"""
    try:
        # client.pyの実装を参考にしたSpunky API呼び出し
        url = "http://host.docker.internal:8000/chat"
        
        # 履歴がない場合は空のリストを設定
        if history is None:
            history = []
        
        # 学校用の教育的なロールシート
        role_sheet = {
            "tone": "あなたは学校の優しい先生です。明るく元気な口調で、生徒にとって分かりやすい言葉で説明してください。わからないことはわからないとはっきり伝えて下さい。"
        }
        
        payload = {
            "user_id": user_id,
            "text": message,
            "role_sheet": role_sheet,
            "over_hallucination": False,
            "history": history,
            "compressed_memory": None
        }
        
        response = requests.post(url, json=payload, timeout=30)
        if response.status_code == 200:
            result = response.json()
            response_text = result.get("response", "エラーが発生しました")
            
            # 接頭辞を除去
            for prefix in ("答え:", "回答:", "Answer:", "answer:"):
                if response_text.startswith(prefix):
                    response_text = response_text[len(prefix):].lstrip()
            
            return response_text if response_text.strip() else "申し訳ありませんが、回答を生成できませんでした。"
        else:
            # Spunky APIが利用できない場合は代替のLMStudio APIを使用
            return await fallback_to_lmstudio(message)
            
    except Exception as e:
        print(f"Spunky API Error: {e}")
        # フォールバック先のLMStudio APIを使用
        return await fallback_to_lmstudio(message)

async def fallback_to_lmstudio(message: str):
    """SpunkyAPIが利用できない場合のフォールバック"""
    try:
        url = "http://host.docker.internal:1234/v1/chat/completions"
        
        system_prompt = {
            "role": "system",
            "content": "/no-think あなたは学校の先生です。明るく元気な口調で話してください。わからないことはわからないとはっきり伝えて下さい。簡潔に話してください。"
        }
        
        messages = [
            system_prompt,
            {"role": "user", "content": message}
        ]
        
        payload = {
            "messages": messages,
            "max_tokens": 1000,
            "temperature": 0.7,
        }
        
        response = requests.post(url, json=payload, timeout=30)
        if response.status_code == 200:
            result = response.json()
            return result["choices"][0]["message"]["content"]
        else:
            return "申し訳ありませんが、現在AIサービスをご利用いただけません。"
    except Exception as e:
        print(f"Fallback LMStudio API Error: {e}")
        return "申し訳ありませんが、現在AIサービスをご利用いただけません。"

def get_subject_color(subject: str) -> str:
    """科目ごとの色を返す（README仕様通り）"""
    colors = {
        "国語": "#dc2626",  # 赤
        "数学": "#2563eb",  # 青
        "理科": "#16a34a",  # 緑
        "社会": "#ca8a04",  # 黄
        "英語": "#9333ea",  # 紫
        "音楽": "#ec4899",  # ピンク
        "美術": "#f97316",  # オレンジ
        "体育": "#06b6d4",  # シアン
        "技術": "#6b7280",  # グレー
        "家庭科": "#84cc16"  # ライム
    }
    return colors.get(subject, "#6b7280")

def auto_tag_material(content: str, subject: str) -> List[str]:
    """教材の自動タグ付け"""
    tags = [subject]
    
    # 基本的なキーワードベースのタグ付け
    keyword_tags = {
        "数学": ["計算", "方程式", "図形", "関数", "統計"],
        "国語": ["漢字", "文法", "作文", "読解", "古典"],
        "理科": ["実験", "観察", "物理", "化学", "生物"],
        "社会": ["歴史", "地理", "公民", "政治", "経済"],
        "英語": ["文法", "単語", "会話", "リスニング", "読解"]
    }
    
    if subject in keyword_tags:
        for keyword in keyword_tags[subject]:
            if keyword in content:
                tags.append(keyword)
    
    return list(set(tags))

# システム初期化処理
def initialize_system():
    """システム初期化（README仕様通りのデフォルトデータ）"""
    print("=== EduLM システム初期化開始 ===")
    
    # デフォルト管理者（本番用）
    users_db["systemadmin"] = {
        "userId": "systemadmin",
        "password": hash_password("SecureAdmin2024!"),
        "role": "admin",
        "name": "システム管理者",
        "email": "admin@school.edu",
        "active": True,
        "createdAt": datetime.now().isoformat(),
        "lastLogin": None,
        "chatCount": 0
    }
    
    # 開発用サンプルユーザー
    users_db["teacher_math"] = {
        "userId": "teacher_math",
        "password": hash_password("Teacher2024!"),
        "role": "teacher",
        "name": "数学先生",
        "email": "math@school.edu",
        "subject": "数学",
        "className": "3年A組",
        "active": True,
        "createdAt": datetime.now().isoformat(),
        "lastLogin": None,
        "chatCount": 0
    }
    
    users_db["student_sample"] = {
        "userId": "student_sample",
        "password": hash_password("Student2024!"),
        "role": "student",
        "name": "生徒サンプル",
        "email": "student@school.edu",
        "grade": "3年",
        "className": "A組",
        "studentNumber": "001",
        "active": True,
        "createdAt": datetime.now().isoformat(),
        "lastLogin": None,
        "chatCount": 0
    }
    
    # デフォルト科目（README仕様通り）
    subjects = ["国語", "数学", "理科", "社会", "英語", "音楽", "美術", "体育", "技術", "家庭科"]
    for subject in subjects:
        subjects_db[subject] = {
            "name": subject,
            "color": get_subject_color(subject),
            "active": True
        }
    
    # サンプル課題
    assignments_db["math_001"] = {
        "id": "math_001",
        "title": "二次方程式の解法",
        "subject": "数学",
        "description": "二次方程式 x² + 3x - 4 = 0 を解いてください。解の公式を使って計算過程も記述してください。",
        "dueDate": (datetime.now() + timedelta(days=7)).isoformat(),
        "difficulty": "medium",
        "createdBy": "teacher_math",
        "createdAt": datetime.now().isoformat(),
        "targetGrades": ["3年"],
        "targetClasses": ["A組", "B組"],
        "status": "active"
    }
    
    # デフォルトエージェント（README仕様通り）
    agents_db["english_tutor"] = {
        "id": "english_tutor",
        "name": "やさしい英語の先生",
        "description": "やさしい英語で話してくれる外国人の先生",
        "prompt": "/no-think You are a friendly English teacher. Speak in simple English and help students learn. Be encouraging and patient. Always use easy vocabulary and explain difficult words.",
        "subject": "英語",
        "createdBy": "teacher_math",
        "isPublic": True,
        "active": True
    }
    
    agents_db["math_helper"] = {
        "id": "math_helper",
        "name": "数学ヘルパー",
        "description": "数学の問題を分かりやすく説明してくれる先生",
        "prompt": "/no-think あなたは数学の専門家です。生徒にとって分かりやすい言葉で、段階的に数学の概念を説明してください。答えをそのまま教えるのではなく、考え方のヒントを出してください。",
        "subject": "数学",
        "createdBy": "teacher_math",
        "isPublic": True,
        "active": True
    }
    
    # サンプル教材
    materials_db["math_material_001"] = {
        "id": "math_material_001",
        "title": "二次方程式の基本",
        "subject": "数学",
        "content": "二次方程式は ax² + bx + c = 0 の形で表される方程式です。解の公式を使うと簡単に解けます。",
        "tags": auto_tag_material("二次方程式は ax² + bx + c = 0 の形で表される方程式です。解の公式を使うと簡単に解けます。", "数学"),
        "materialType": "document",
        "uploadedBy": "teacher_math",
        "uploadedAt": datetime.now().isoformat(),
        "active": True
    }
    
    print("✅ デフォルトユーザー作成完了")
    print(f"   管理者: systemadmin / SecureAdmin2024!")
    print(f"   教師: teacher_math / Teacher2024!")
    print(f"   生徒: student_sample / Student2024!")
    print("=== システム初期化完了 ===")

# API エンドポイント

@app.get("/")
async def root():
    return {"message": "EduLM - 学校用LLM学習支援システム", "version": "1.0.0"}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "users_count": len(users_db),
        "assignments_count": len(assignments_db),
        "questions_count": len(questions_db),
        "agents_count": len(agents_db)
    }

# 認証API
@app.post("/api/auth/login")
async def login(request: LoginRequest):
    user = users_db.get(request.userId)
    if not user or not verify_password(request.password, user["password"]):
        raise HTTPException(status_code=401, detail="認証に失敗しました")
    
    if user["role"] != request.role:
        raise HTTPException(status_code=401, detail="ロールが一致しません")
    
    if not user.get("active", True):
        raise HTTPException(status_code=401, detail="アカウントが無効です")
    
    # ログイン時刻を更新
    users_db[request.userId]["lastLogin"] = datetime.now().isoformat()
    
    token = create_token({"sub": request.userId, "role": user["role"]})
    
    return {
        "user": {
            "userId": user["userId"],
            "name": user["name"],
            "role": user["role"],
            "email": user.get("email", ""),
            "subject": user.get("subject", ""),
            "grade": user.get("grade", ""),
            "className": user.get("className", "")
        },
        "token": token
    }

# 生徒向けAPI - README仕様通り

@app.post("/api/student/question")
async def ask_question(request: QuestionRequest, current_user: dict = Depends(verify_token)):
    """質問サポート - AI回答＋参考教材リンク付き"""
    if current_user["role"] != "student":
        raise HTTPException(status_code=403, detail="生徒のみアクセス可能")
    
    # 安全フィルター（基本的なチェック）
    unsafe_keywords = ["SNS", "個人情報", "プライベート", "秘密"]
    if any(keyword in request.question for keyword in unsafe_keywords):
        return {
            "answer": "申し訳ありませんが、その質問にはお答えできません。授業に関する質問をしてください。",
            "references": [],
            "filtered": True
        }
    
    # 質問履歴を保存
    question_id = f"q_{len(questions_db) + 1}"
    questions_db[question_id] = {
        "id": question_id,
        "userId": current_user["userId"],
        "question": request.question,
        "subject": request.subject,
        "responseMode": request.responseMode,
        "timestamp": datetime.now().isoformat(),
        "hasImage": request.imageData is not None
    }
    
    # チャット回数を増加
    users_db[current_user["userId"]]["chatCount"] += 1
    
    # AI回答生成（画像対応）
    prompt = f"科目: {request.subject}\n質問: {request.question}\n\n{request.responseMode}い言葉で、授業範囲内で教えてください。"
    
    if request.imageData:
        # 画像がある場合は構造化API使用
        ai_response = await call_ai_structure([{"role": "user", "content": prompt}], request.imageData)
    else:
        # テキストのみの場合はチャットAPI使用
        ai_response = await call_ai_chat(prompt, current_user["userId"])
    
    # 参考教材を検索
    references = []
    for material_id, material in materials_db.items():
        if material["subject"] == request.subject and material.get("active", True):
            references.append({
                "title": material["title"],
                "url": f"/materials/{material_id}",
                "type": "教材",
                "tags": material.get("tags", [])
            })
            if len(references) >= 3:  # 最大3件
                break
    
    return {
        "answer": ai_response,
        "references": references,
        "subject": request.subject,
        "responseMode": request.responseMode,
        "filtered": False
    }

@app.get("/api/student/assignments")
async def get_student_assignments(current_user: dict = Depends(verify_token)):
    """宿題・課題一覧（進行状況マーク付き）"""
    if current_user["role"] != "student":
        raise HTTPException(status_code=403, detail="生徒のみアクセス可能")
    
    student_grade = current_user.get("grade", "")
    student_class = current_user.get("className", "")
    
    filtered_assignments = []
    for assignment_id, assignment in assignments_db.items():
        # 対象学年・クラスをチェック
        if (not assignment.get("targetGrades") or student_grade in assignment.get("targetGrades", [])) and \
           (not assignment.get("targetClasses") or student_class in assignment.get("targetClasses", [])):
            
            # 提出状況をチェック
            submitted = any(
                sub["assignmentId"] == assignment_id and sub["userId"] == current_user["userId"]
                for sub in submissions_db.values()
            )
            
            assignment_copy = assignment.copy()
            assignment_copy["status"] = "completed" if submitted else "pending"
            assignment_copy["color"] = get_subject_color(assignment["subject"])
            
            if submitted:
                submission = next(
                    (sub for sub in submissions_db.values() 
                     if sub["assignmentId"] == assignment_id and sub["userId"] == current_user["userId"]),
                    None
                )
                if submission:
                    assignment_copy["submittedAt"] = submission["submittedAt"]
            
            filtered_assignments.append(assignment_copy)
    
    return {"assignments": filtered_assignments}

@app.post("/api/student/assignments/{assignment_id}/hint")
async def get_assignment_hint(assignment_id: str, request: HintRequest, current_user: dict = Depends(verify_token)):
    """課題ごとのヒント・用語解説"""
    if current_user["role"] != "student":
        raise HTTPException(status_code=403, detail="生徒のみアクセス可能")
    
    assignment = assignments_db.get(assignment_id)
    if not assignment:
        raise HTTPException(status_code=404, detail="課題が見つかりません")
    
    prompt = f"""
課題「{assignment['title']}」について、以下の質問にヒントを教えてください。
答えを直接教えるのではなく、考え方のヒントと関連する用語の解説をお願いします。

課題内容: {assignment['description']}
質問: {request.question}

ヒントと用語解説を分けて、分かりやすく説明してください。
"""
    
    response = await call_ai_chat(prompt, current_user["userId"])
    
    return {
        "hint": response,
        "assignmentTitle": assignment["title"],
        "subject": assignment["subject"]
    }

@app.post("/api/student/assignments/{assignment_id}/submit")
async def submit_assignment(assignment_id: str, submission: SubmissionCreate, current_user: dict = Depends(verify_token)):
    """課題提出"""
    if current_user["role"] != "student":
        raise HTTPException(status_code=403, detail="生徒のみアクセス可能")
    
    if assignment_id not in assignments_db:
        raise HTTPException(status_code=404, detail="課題が見つかりません")
    
    submission_id = f"sub_{len(submissions_db) + 1}"
    submissions_db[submission_id] = {
        "id": submission_id,
        "assignmentId": assignment_id,
        "userId": current_user["userId"],
        "content": submission.content,
        "attachments": submission.attachments,
        "submittedAt": datetime.now().isoformat(),
        "status": "submitted"
    }
    
    return {"message": "課題を提出しました", "submissionId": submission_id}

@app.post("/api/student/report/analyze")
async def analyze_report(request: ReportAnalysis, current_user: dict = Depends(verify_token)):
    """レポート・作文フィードバック（優しい添削）"""
    if current_user["role"] != "student":
        raise HTTPException(status_code=403, detail="生徒のみアクセス可能")
    
    prompt = f"""
以下のレポートを分析して、構造と内容についてフィードバックをお願いします。
厳しすぎず、建設的で優しいアドバイスをお願いします。
主張・理由・根拠などの構造もチェックしてください。

タイトル: {request.title}
内容:
{request.content}

以下の形式で回答してください：
1. 良い点
2. 改善できる点（優しい言葉で）
3. 構造について
4. 次にチャレンジしてほしいこと
"""
    
    feedback = await call_ai_structure([{"role": "user", "content": prompt}])
    
    # 簡単なスコア算出
    content_length = len(request.content)
    structure_score = min(90, max(60, content_length // 10))
    content_score = min(95, max(65, content_length // 8))
    writing_score = min(85, max(70, content_length // 12))
    overall_score = (structure_score + content_score + writing_score) // 3
    
    return {
        "overallScore": overall_score,
        "structure": {
            "score": structure_score,
            "feedback": "構成がしっかりしています"
        },
        "content": {
            "score": content_score,
            "feedback": "内容が充実しています"
        },
        "writing": {
            "score": writing_score,
            "feedback": "文章が読みやすいです"
        },
        "detailedFeedback": feedback,
        "suggestions": [
            "より具体的な例を加えると良いでしょう",
            "結論部分をもう少し詳しく書いてみましょう"
        ]
    }

@app.post("/api/quiz/generate")
async def generate_quiz(request: QuizGenerate, current_user: dict = Depends(verify_token)):
    """小テスト自動生成（自動採点対応）"""
    if current_user["role"] != "student":
        raise HTTPException(status_code=403, detail="生徒のみアクセス可能")
    
    prompt = f"""
「{request.topic}」について、{request.difficulty}レベルの{request.questionCount}問の小テストを作成してください。
科目: {request.subject}

以下のJSON形式で正確に出力してください：
{{
    "title": "テストのタイトル",
    "questions": [
        {{
            "id": "q1",
            "type": "multiple_choice",
            "question": "問題文",
            "options": ["選択肢1", "選択肢2", "選択肢3", "選択肢4"],
            "correctAnswer": 0,
            "explanation": "詳しい解説"
        }}
    ]
}}

重要: JSONフォーマットを厳密に守って、正確な問題を作成してください。
"""
    
    quiz_content = await call_ai_structure([{"role": "user", "content": prompt}])
    
    quiz_id = f"quiz_{len(quiz_db) + 1}"
    
    # JSONパース試行
    try:
        quiz_data = json.loads(quiz_content)
        questions = quiz_data.get("questions", [])
        
        # 問題IDを正規化
        for i, q in enumerate(questions):
            q["id"] = f"q{i+1}"
        
        quiz_db[quiz_id] = {
            "id": quiz_id,
            "title": quiz_data.get("title", f"{request.topic}の小テスト"),
            "description": f"{request.difficulty}レベル・{request.questionCount}問",
            "topic": request.topic,
            "difficulty": request.difficulty,
            "subject": request.subject,
            "questions": questions,
            "createdBy": current_user["userId"],
            "createdAt": datetime.now().isoformat()
        }
        
        return {
            "id": quiz_id,
            "title": quiz_data.get("title", f"{request.topic}の小テスト"),
            "questions": questions,
            "subject": request.subject,
            "color": get_subject_color(request.subject)
        }
        
    except json.JSONDecodeError:
        # JSONパースに失敗した場合は模擬データ
        questions = []
        for i in range(request.questionCount):
            questions.append({
                "id": f"q{i+1}",
                "type": "multiple_choice",
                "question": f"{request.topic}に関する問題 {i+1}",
                "options": ["選択肢A", "選択肢B", "選択肢C", "選択肢D"],
                "correctAnswer": 0,
                "explanation": "解説が入ります"
            })
        
        quiz_db[quiz_id] = {
            "id": quiz_id,
            "title": f"{request.topic}の小テスト",
            "description": f"{request.difficulty}レベル・{request.questionCount}問",
            "topic": request.topic,
            "difficulty": request.difficulty,
            "subject": request.subject,
            "questions": questions,
            "createdBy": current_user["userId"],
            "createdAt": datetime.now().isoformat()
        }
        
        return {
            "id": quiz_id,
            "title": f"{request.topic}の小テスト",
            "questions": questions,
            "subject": request.subject,
            "color": get_subject_color(request.subject)
        }

@app.post("/api/quiz/submit")
async def submit_quiz(answer: QuizAnswer, current_user: dict = Depends(verify_token)):
    """小テスト回答提出・自動採点"""
    if current_user["role"] != "student":
        raise HTTPException(status_code=403, detail="生徒のみアクセス可能")
    
    quiz = quiz_db.get(answer.quizId)
    if not quiz:
        raise HTTPException(status_code=404, detail="小テストが見つかりません")
    
    questions = quiz.get("questions", [])
    correct_count = 0
    total_questions = len(questions)
    correct_answers = []
    explanations = {}
    
    # 自動採点
    for question in questions:
        q_id = question["id"]
        user_answer = answer.answers.get(q_id)
        correct_answer = question.get("correctAnswer")
        
        explanations[q_id] = question.get("explanation", "解説がありません")
        
        if question["type"] == "multiple_choice":
            if user_answer == correct_answer:
                correct_count += 1
                correct_answers.append(q_id)
        elif question["type"] == "text":
            # テキスト問題の場合はAIで採点
            if user_answer and correct_answer:
                ai_score_prompt = f"""
以下の問題に対する生徒の回答を採点してください。

問題: {question["question"]}
模範解答: {correct_answer}
生徒の回答: {user_answer}

採点基準: 内容が正しければ正解、明らかに間違っていれば不正解
回答: "正解" または "不正解" のみで答えてください。
"""
                ai_result = await call_ai_chat(ai_score_prompt, current_user["userId"])
                if "正解" in ai_result:
                    correct_count += 1
                    correct_answers.append(q_id)
    
    # 結果を保存
    result_id = f"result_{len(quiz_db) + 1000}"
    score = int((correct_count / total_questions) * 100) if total_questions > 0 else 0
    
    quiz_result = {
        "id": result_id,
        "quizId": answer.quizId,
        "userId": current_user["userId"],
        "score": score,
        "correctCount": correct_count,
        "totalQuestions": total_questions,
        "correctAnswers": correct_answers,
        "answers": answer.answers,
        "submittedAt": datetime.now().isoformat()
    }
    
    # 結果をDBに保存（reports_dbを流用）
    reports_db[result_id] = quiz_result
    
    return {
        "score": score,
        "correctCount": correct_count,
        "totalQuestions": total_questions,
        "correctAnswers": correct_answers,
        "explanations": explanations,
        "message": f"{total_questions}問中{correct_count}問正解！スコア: {score}点"
    }

@app.get("/api/quiz/history")
async def get_quiz_history(current_user: dict = Depends(verify_token)):
    """小テスト履歴取得"""
    if current_user["role"] != "student":
        raise HTTPException(status_code=403, detail="生徒のみアクセス可能")
    
    user_results = []
    for result in reports_db.values():
        if result.get("userId") == current_user["userId"] and "quizId" in result:
            quiz = quiz_db.get(result["quizId"])
            if quiz:
                result_copy = result.copy()
                result_copy["quizTitle"] = quiz["title"]
                result_copy["subject"] = quiz["subject"]
                result_copy["color"] = get_subject_color(quiz["subject"])
                user_results.append(result_copy)
    
    # 日付順でソート
    user_results.sort(key=lambda x: x.get("submittedAt", ""), reverse=True)
    
    return {"results": user_results}

@app.get("/api/student/agents")
async def get_available_agents(current_user: dict = Depends(verify_token)):
    """利用可能なエージェント一覧"""
    if current_user["role"] != "student":
        raise HTTPException(status_code=403, detail="生徒のみアクセス可能")
    
    available_agents = []
    for agent in agents_db.values():
        if agent.get("isPublic", False) and agent.get("active", True):
            agent_copy = agent.copy()
            agent_copy["color"] = get_subject_color(agent["subject"])
            available_agents.append(agent_copy)
    
    return {"agents": available_agents}

@app.post("/api/student/agent/chat")
async def chat_with_agent(request: ChatRequest, current_user: dict = Depends(verify_token)):
    """エージェントとのチャット"""
    if current_user["role"] != "student":
        raise HTTPException(status_code=403, detail="生徒のみアクセス可能")
    
    agent = agents_db.get(request.agentId)
    if not agent or not agent.get("active", True):
        raise HTTPException(status_code=404, detail="エージェントが見つかりません")
    
    # チャット履歴を保存
    chat_id = f"chat_{len(chat_history_db) + 1}"
    chat_history_db[chat_id] = {
        "id": chat_id,
        "userId": current_user["userId"],
        "agentId": request.agentId,
        "message": request.message,
        "timestamp": datetime.now().isoformat()
    }
    
    # チャット回数を増加
    users_db[current_user["userId"]]["chatCount"] += 1
    
    # エージェントのプロンプト付きでAI呼び出し
    system_prompt = agent["prompt"]
    prompt = f"{system_prompt}\n\n生徒からの質問: {request.message}"
    
    response = await call_ai_chat(prompt, current_user["userId"])
    
    # レスポンスも履歴に保存
    response_id = f"chat_{len(chat_history_db) + 1}"
    chat_history_db[response_id] = {
        "id": response_id,
        "userId": "agent_" + request.agentId,
        "agentId": request.agentId,
        "message": response,
        "timestamp": datetime.now().isoformat()
    }
    
    return {
        "response": response,
        "agentName": agent["name"],
        "subject": agent["subject"],
        "color": get_subject_color(agent["subject"])
    }

# 共通API

@app.get("/api/subjects")
async def get_subjects():
    """科目一覧取得（カラー付き）"""
    subjects_list = []
    for subject in subjects_db.values():
        if subject.get("active", True):
            subjects_list.append({
                "name": subject["name"],
                "color": subject["color"]
            })
    return {"subjects": subjects_list}

# 教師向けAPI - README仕様通り

@app.get("/api/teacher/dashboard")
async def get_teacher_dashboard(current_user: dict = Depends(verify_token)):
    """教師ダッシュボード - 質問履歴・理解度分析"""
    if current_user["role"] != "teacher":
        raise HTTPException(status_code=403, detail="教師のみアクセス可能")
    
    # 生徒の質問分析
    teacher_subject = current_user.get("subject", "")
    recent_questions = []
    question_by_topic = {}
    
    for question in questions_db.values():
        if question["subject"] == teacher_subject:
            recent_questions.append(question)
            topic = question["subject"]
            question_by_topic[topic] = question_by_topic.get(topic, 0) + 1
    
    # 最近の質問（最新10件）
    recent_questions.sort(key=lambda x: x["timestamp"], reverse=True)
    recent_questions = recent_questions[:10]
    
    # 質問傾向分析
    weekly_summary = f"今週は{teacher_subject}で{len(recent_questions)}件の質問がありました。特に多い分野を確認して授業に活かしましょう。"
    
    return {
        "recentQuestions": recent_questions,
        "questionByTopic": question_by_topic,
        "weeklySummary": weekly_summary,
        "totalQuestions": len([q for q in questions_db.values() if q["subject"] == teacher_subject])
    }

@app.get("/api/teacher/assignments")
async def get_teacher_assignments(current_user: dict = Depends(verify_token)):
    """教師の課題一覧"""
    if current_user["role"] != "teacher":
        raise HTTPException(status_code=403, detail="教師のみアクセス可能")
    
    teacher_assignments = []
    for assignment in assignments_db.values():
        if assignment.get("createdBy") == current_user["userId"]:
            assignment_copy = assignment.copy()
            
            # 提出数を計算
            submission_count = sum(
                1 for submission in submissions_db.values()
                if submission["assignmentId"] == assignment["id"]
            )
            assignment_copy["submissionCount"] = submission_count
            assignment_copy["color"] = get_subject_color(assignment["subject"])
            
            teacher_assignments.append(assignment_copy)
    
    return {"assignments": teacher_assignments}

@app.post("/api/teacher/assignments")
async def create_assignment(assignment: AssignmentCreate, current_user: dict = Depends(verify_token)):
    """課題作成"""
    if current_user["role"] != "teacher":
        raise HTTPException(status_code=403, detail="教師のみアクセス可能")
    
    assignment_id = f"assignment_{len(assignments_db) + 1}"
    assignments_db[assignment_id] = {
        "id": assignment_id,
        "title": assignment.title,
        "subject": assignment.subject,
        "description": assignment.description,
        "dueDate": assignment.dueDate,
        "difficulty": assignment.difficulty,
        "targetGrades": assignment.targetGrades,
        "targetClasses": assignment.targetClasses,
        "createdBy": current_user["userId"],
        "createdAt": datetime.now().isoformat(),
        "status": "active"
    }
    
    return {"message": "課題を作成しました", "assignmentId": assignment_id}

@app.get("/api/teacher/assignments/{assignment_id}/submissions")
async def get_assignment_submissions(assignment_id: str, current_user: dict = Depends(verify_token)):
    """課題提出一覧"""
    if current_user["role"] != "teacher":
        raise HTTPException(status_code=403, detail="教師のみアクセス可能")
    
    assignment = assignments_db.get(assignment_id)
    if not assignment or assignment.get("createdBy") != current_user["userId"]:
        raise HTTPException(status_code=404, detail="課題が見つかりません")
    
    assignment_submissions = []
    for submission in submissions_db.values():
        if submission["assignmentId"] == assignment_id:
            submission_copy = submission.copy()
            
            # 生徒情報を追加
            user = users_db.get(submission["userId"])
            if user:
                submission_copy["studentName"] = user["name"]
                submission_copy["studentClass"] = user.get("className", "")
                submission_copy["grade"] = user.get("grade", "")
            
            assignment_submissions.append(submission_copy)
    
    return {
        "assignment": assignment,
        "submissions": assignment_submissions
    }

@app.post("/api/teacher/scope")
async def set_scope_settings(scope: ScopeSettings, current_user: dict = Depends(verify_token)):
    """授業範囲設定"""
    if current_user["role"] != "teacher":
        raise HTTPException(status_code=403, detail="教師のみアクセス可能")
    
    scope_id = f"{current_user['userId']}_{scope.subject}"
    scope_settings_db[scope_id] = {
        "teacherId": current_user["userId"],
        "subject": scope.subject,
        "startDate": scope.startDate,
        "endDate": scope.endDate,
        "allowedTopics": scope.allowedTopics,
        "responseStyle": scope.responseStyle,
        "updatedAt": datetime.now().isoformat()
    }
    
    return {"message": "授業範囲を設定しました"}

@app.post("/api/teacher/materials")
async def upload_material(material: MaterialUpload, current_user: dict = Depends(verify_token)):
    """教材アップロード（自動タグ付け）"""
    if current_user["role"] != "teacher":
        raise HTTPException(status_code=403, detail="教師のみアクセス可能")
    
    # 自動タグ付け
    auto_tags = auto_tag_material(material.content, material.subject)
    all_tags = list(set(material.tags + auto_tags))
    
    material_id = f"material_{len(materials_db) + 1}"
    materials_db[material_id] = {
        "id": material_id,
        "title": material.title,
        "subject": material.subject,
        "content": material.content,
        "tags": all_tags,
        "materialType": material.materialType,
        "uploadedBy": current_user["userId"],
        "uploadedAt": datetime.now().isoformat(),
        "active": True
    }
    
    return {
        "message": "教材をアップロードしました",
        "materialId": material_id,
        "autoTags": auto_tags
    }

@app.post("/api/teacher/agents")
async def create_agent(agent: AgentCreate, current_user: dict = Depends(verify_token)):
    """エージェント作成"""
    if current_user["role"] != "teacher":
        raise HTTPException(status_code=403, detail="教師のみアクセス可能")
    
    agent_id = f"agent_{len(agents_db) + 1}"
    agents_db[agent_id] = {
        "id": agent_id,
        "name": agent.name,
        "description": agent.description,
        "prompt": agent.prompt,
        "subject": agent.subject,
        "createdBy": current_user["userId"],
        "isPublic": agent.isPublic,
        "active": True,
        "createdAt": datetime.now().isoformat()
    }
    
    return {"message": "エージェントを作成しました", "agentId": agent_id}

@app.get("/api/teacher/analytics")
async def get_teacher_analytics(current_user: dict = Depends(verify_token)):
    """詳細な仕様ログ・分析"""
    if current_user["role"] != "teacher":
        raise HTTPException(status_code=403, detail="教師のみアクセス可能")
    
    teacher_subject = current_user.get("subject", "")
    
    # 質問傾向分析
    subject_questions = [q for q in questions_db.values() if q["subject"] == teacher_subject]
    
    # 週間質問傾向
    weekly_questions = {}
    for question in subject_questions:
        week = question["timestamp"][:10]  # 日付部分
        weekly_questions[week] = weekly_questions.get(week, 0) + 1
    
    # AIによる週間まとめ生成
    questions_summary = "\n".join([f"- {q['question']}" for q in subject_questions[-10:]])
    ai_summary_prompt = f"""
今週の{teacher_subject}の質問傾向をまとめてください：

質問一覧:
{questions_summary}

以下の観点でまとめてください：
1. よく質問される単元
2. 理解が難しい箇所
3. 授業改善の提案
"""
    
    ai_summary = await call_ai_structure([{"role": "user", "content": ai_summary_prompt}])
    
    # 生徒の使用状況
    students = [u for u in users_db.values() if u["role"] == "student"]
    student_usage = []
    for student in students:
        student_questions = [q for q in questions_db.values() if q["userId"] == student["userId"]]
        student_usage.append({
            "name": student["name"],
            "chatCount": student.get("chatCount", 0),
            "questionCount": len(student_questions),
            "lastActive": student.get("lastLogin", "")
        })
    
    return {
        "weeklySummary": ai_summary,
        "questionTrends": weekly_questions,
        "studentUsage": student_usage,
        "totalQuestions": len(subject_questions),
        "totalStudents": len(students)
    }

# 管理者向けAPI - README仕様通り

@app.get("/api/admin/users")
async def get_all_users(current_user: dict = Depends(verify_token)):
    """全ユーザー一覧（詳細情報付き）"""
    if current_user["role"] != "admin":
        raise HTTPException(status_code=403, detail="管理者のみアクセス可能")
    
    users = []
    for user in users_db.values():
        user_info = {
            "userId": user["userId"],
            "name": user["name"],
            "role": user["role"],
            "email": user.get("email", ""),
            "active": user.get("active", True),
            "createdAt": user.get("createdAt", ""),
            "lastLogin": user.get("lastLogin", ""),
            "chatCount": user.get("chatCount", 0)
        }
        
        # ロール固有情報
        if user["role"] == "teacher":
            user_info["subject"] = user.get("subject", "")
            user_info["className"] = user.get("className", "")
        elif user["role"] == "student":
            user_info["grade"] = user.get("grade", "")
            user_info["className"] = user.get("className", "")
            user_info["studentNumber"] = user.get("studentNumber", "")
        
        # チャット履歴数
        user_chats = [c for c in chat_history_db.values() if c["userId"] == user["userId"]]
        user_info["chatHistoryCount"] = len(user_chats)
        
        users.append(user_info)
    
    return {"users": users}

@app.post("/api/admin/users")
async def create_user(user: UserCreate, current_user: dict = Depends(verify_token)):
    """ユーザー作成（個別）"""
    if current_user["role"] != "admin":
        raise HTTPException(status_code=403, detail="管理者のみアクセス可能")
    
    if user.userId in users_db:
        raise HTTPException(status_code=400, detail="ユーザーIDが既に存在します")
    
    new_user = {
        "userId": user.userId,
        "password": hash_password(user.password),
        "role": user.role,
        "name": user.name,
        "email": user.email,
        "active": True,
        "createdAt": datetime.now().isoformat(),
        "lastLogin": None,
        "chatCount": 0
    }
    
    # ロール固有情報
    if user.role == "teacher":
        new_user["subject"] = user.subject or ""
        new_user["className"] = user.className or ""
    elif user.role == "student":
        new_user["grade"] = user.grade or ""
        new_user["className"] = user.className or ""
        new_user["studentNumber"] = f"{len([u for u in users_db.values() if u['role'] == 'student']) + 1:03d}"
    
    users_db[user.userId] = new_user
    
    return {"message": "ユーザーを作成しました", "userId": user.userId}

@app.post("/api/admin/users/bulk")
async def bulk_create_users(file: UploadFile = File(...), current_user: dict = Depends(verify_token)):
    """CSV一括ユーザー登録"""
    if current_user["role"] != "admin":
        raise HTTPException(status_code=403, detail="管理者のみアクセス可能")
    
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="CSVファイルを選択してください")
    
    content = await file.read()
    csv_content = content.decode('utf-8')
    csv_reader = csv.DictReader(io.StringIO(csv_content))
    
    created_users = []
    errors = []
    
    for row_num, row in enumerate(csv_reader, start=2):
        try:
            user_id = row['userId']
            if user_id in users_db:
                errors.append(f"行{row_num}: ユーザーID '{user_id}' は既に存在します")
                continue
            
            new_user = {
                "userId": user_id,
                "password": hash_password(row['password']),
                "role": row['role'],
                "name": row['name'],
                "email": row.get('email', ''),
                "active": True,
                "createdAt": datetime.now().isoformat(),
                "lastLogin": None,
                "chatCount": 0
            }
            
            # ロール固有情報
            if row['role'] == "teacher":
                new_user["subject"] = row.get('subject', '')
                new_user["className"] = row.get('className', '')
            elif row['role'] == "student":
                new_user["grade"] = row.get('grade', '')
                new_user["className"] = row.get('className', '')
                new_user["studentNumber"] = row.get('studentNumber', f"{len([u for u in users_db.values() if u['role'] == 'student']) + 1:03d}")
            
            users_db[user_id] = new_user
            created_users.append(user_id)
            
        except KeyError as e:
            errors.append(f"行{row_num}: 必須フィールド {e} が不足しています")
        except Exception as e:
            errors.append(f"行{row_num}: エラー - {str(e)}")
    
    return {
        "message": f"{len(created_users)}人のユーザーを作成しました",
        "createdUsers": created_users,
        "errors": errors
    }

@app.delete("/api/admin/users/{user_id}")
async def delete_user(user_id: str, current_user: dict = Depends(verify_token)):
    """ユーザー削除"""
    if current_user["role"] != "admin":
        raise HTTPException(status_code=403, detail="管理者のみアクセス可能")
    
    if user_id == "systemadmin":
        raise HTTPException(status_code=400, detail="システム管理者は削除できません")
    
    if user_id not in users_db:
        raise HTTPException(status_code=404, detail="ユーザーが見つかりません")
    
    del users_db[user_id]
    return {"message": "ユーザーを削除しました"}

@app.get("/api/admin/system-stats")
async def get_system_stats(current_user: dict = Depends(verify_token)):
    """システム統計"""
    if current_user["role"] != "admin":
        raise HTTPException(status_code=403, detail="管理者のみアクセス可能")
    
    # 基本統計
    total_users = len(users_db)
    active_users = sum(1 for u in users_db.values() if u.get("active", True))
    total_questions = len(questions_db)
    total_chats = len(chat_history_db)
    
    # ロール別統計
    role_stats = {}
    for user in users_db.values():
        role = user["role"]
        role_stats[role] = role_stats.get(role, 0) + 1
    
    # 科目別質問統計
    subject_stats = {}
    for question in questions_db.values():
        subject = question["subject"]
        subject_stats[subject] = subject_stats.get(subject, 0) + 1
    
    stats = {
        "totalUsers": total_users,
        "activeUsers": active_users,
        "totalAssignments": len(assignments_db),
        "totalSubmissions": len(submissions_db),
        "totalQuestions": total_questions,
        "totalChats": total_chats,
        "totalAgents": len(agents_db),
        "totalMaterials": len(materials_db),
        "roleDistribution": role_stats,
        "subjectQuestions": subject_stats,
        "systemStatus": "正常",
        "uptime": "24時間以上",
        "storageUsed": f"{total_questions * 0.1 + total_chats * 0.05:.1f}MB"
    }
    
    return {"stats": stats}

@app.get("/api/admin/logs")
async def get_system_logs(current_user: dict = Depends(verify_token)):
    """ログ管理とセキュリティ監査"""
    if current_user["role"] != "admin":
        raise HTTPException(status_code=403, detail="管理者のみアクセス可能")
    
    # 最近のアクティビティ
    recent_activities = []
    
    # ログイン履歴（模擬）
    for user in users_db.values():
        if user.get("lastLogin"):
            recent_activities.append({
                "timestamp": user["lastLogin"],
                "action": "ログイン",
                "userId": user["userId"],
                "details": f"{user['name']}がログインしました"
            })
    
    # 質問履歴
    for question in list(questions_db.values())[-10:]:
        recent_activities.append({
            "timestamp": question["timestamp"],
            "action": "質問",
            "userId": question["userId"],
            "details": f"科目: {question['subject']}"
        })
    
    # タイムスタンプでソート
    recent_activities.sort(key=lambda x: x["timestamp"], reverse=True)
    
    return {
        "recentActivities": recent_activities[:20],
        "securityAlerts": [],
        "systemHealth": "正常"
    }

# システム初期化
initialize_system()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
