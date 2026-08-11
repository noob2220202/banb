"""
광고/홍보글 자동 차단 텔레그램 봇

그룹 채팅의 메시지를 OpenAI API로 분석해서 홍보성 글이면
메시지 삭제 + 작성자 차단 후, 차단 해제 버튼이 달린 안내 메시지를 보냅니다.
"""

import html
import json
import logging
import os
import time

from dotenv import load_dotenv
from openai import AsyncOpenAI
from telegram import (
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Update,
)
from telegram.constants import ChatMemberStatus, ChatType, ParseMode
from telegram.error import TelegramError
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

load_dotenv()

TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
# 이 확신도(0~1) 이상일 때만 차단
BAN_THRESHOLD = float(os.environ.get("BAN_THRESHOLD", "0.8"))
# 관리자 목록 캐시 시간(초)
ADMIN_CACHE_TTL = 300

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("ad-ban-bot")

openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)

CLASSIFY_SYSTEM_PROMPT = """\
너는 텔레그램 그룹 채팅의 스팸/홍보글 감지기다.
주어진 메시지가 '홍보/광고성 글'인지 판별하라.

홍보/광고성 글의 예:
- 상품, 서비스, 사이트, 채널, 오픈채팅 등의 홍보
- 도박, 토토, 카지노, 코인 리딩방, 주식 리딩방 광고
- 성인물, 만남, 조건만남 광고
- 대출, 재테크, 부업, 고수익 알바 권유
- DB 판매 (대출DB, 보험DB, 주식DB, 해킹DB 등 개인정보/명단 판매)
- 대리홍보, 홍보대행, 텔레그램 홍보/마케팅 대행, 매크로/자동 홍보 서비스
- 사채, 개인돈, 작업대출, 통장/테더 거래, 수수료 제안 (토스실장, 중개대표 등 지칭)
- 계정/솔루션/오토프로그램 판매
- 무차별적인 링크/연락처(@아이디) 유포, 초대 유도

홍보글의 전형적 특징 (참고 신호):
- 이모지를 과도하게 나열하거나 장식용으로 도배
- @아이디, 링크, 연락처를 남기며 연락 유도
- 검색 노출용 해시태그/키워드를 죽 나열
- 대상이 불특정 다수("사장님들", "대표님", "실장님" 호칭)

홍보가 아닌 것의 예:
- 일상 대화, 질문, 정보 공유, 농담
- 대화 맥락에서 자연스럽게 링크를 공유하는 것
- 홍보글에 대해 이야기하거나 인용하는 것

반드시 아래 JSON 형식으로만 답하라:
{"is_ad": true/false, "confidence": 0.0~1.0, "reason": "한 줄 이유(한국어)"}
"""


async def classify_message(text: str) -> dict:
    """메시지가 홍보글인지 OpenAI로 분류한다."""
    response = await openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": CLASSIFY_SYSTEM_PROMPT},
            {"role": "user", "content": text[:2000]},
        ],
        response_format={"type": "json_object"},
        temperature=0,
        max_tokens=150,
    )
    result = json.loads(response.choices[0].message.content)
    return {
        "is_ad": bool(result.get("is_ad", False)),
        "confidence": float(result.get("confidence", 0.0)),
        "reason": str(result.get("reason", "")),
    }


async def get_admin_ids(chat_id: int, context: ContextTypes.DEFAULT_TYPE) -> set[int]:
    """관리자 ID 목록을 캐시와 함께 가져온다."""
    cache = context.bot_data.setdefault("admin_cache", {})
    cached = cache.get(chat_id)
    now = time.monotonic()
    if cached and now - cached["at"] < ADMIN_CACHE_TTL:
        return cached["ids"]
    admins = await context.bot.get_chat_administrators(chat_id)
    ids = {member.user.id for member in admins}
    cache[chat_id] = {"ids": ids, "at": now}
    return ids


def user_mention(user_id: int, name: str) -> str:
    return f'<a href="tg://user?id={user_id}">{html.escape(name)}</a>'


async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    user = update.effective_user
    chat = update.effective_chat

    if not message or not user or not chat:
        return
    if chat.type not in (ChatType.GROUP, ChatType.SUPERGROUP):
        return
    if user.is_bot:
        return

    text = message.text or message.caption or ""
    if len(text.strip()) < 5:
        return

    # 관리자는 검사하지 않음
    try:
        admin_ids = await get_admin_ids(chat.id, context)
    except TelegramError:
        admin_ids = set()
    if user.id in admin_ids:
        return

    try:
        verdict = await classify_message(text)
    except Exception:
        logger.exception("OpenAI 분류 실패 (chat=%s)", chat.id)
        return

    if not verdict["is_ad"] or verdict["confidence"] < BAN_THRESHOLD:
        return

    logger.info(
        "홍보글 감지: chat=%s user=%s(%s) conf=%.2f reason=%s",
        chat.id, user.full_name, user.id, verdict["confidence"], verdict["reason"],
    )

    # 1) 메시지 삭제
    try:
        await message.delete()
    except TelegramError:
        logger.warning("메시지 삭제 실패 (권한 확인 필요)")

    # 2) 작성자 차단
    try:
        await context.bot.ban_chat_member(chat.id, user.id)
    except TelegramError:
        logger.exception("차단 실패 (봇에게 '사용자 차단' 권한이 필요합니다)")
        return

    # 3) 차단 완료 메시지 + 해제 버튼
    preview = text.strip()
    if len(preview) > 200:
        preview = preview[:200] + "…"

    notice = (
        "🚫 <b>홍보글 감지 — 자동 차단 완료</b>\n"
        "━━━━━━━━━━━━━━━\n"
        f"👤 <b>사용자:</b> {user_mention(user.id, user.full_name)}\n"
        f"🎯 <b>확신도:</b> <code>{verdict['confidence'] * 100:.0f}%</code>\n"
        f"📋 <b>사유:</b> <i>{html.escape(verdict['reason'])}</i>\n\n"
        "💬 <b>감지된 메시지</b>\n"
        f"<blockquote>{html.escape(preview)}</blockquote>\n"
        "⚠️ <i>오탐이라면 관리자가 아래 버튼으로 즉시 해제할 수 있습니다.</i>"
    )
    # 콜백 데이터는 64바이트 제한이 있어 이름은 메모리에 따로 저장
    context.bot_data.setdefault("banned_names", {})[user.id] = user.full_name
    keyboard = InlineKeyboardMarkup([[
        InlineKeyboardButton(
            "🔓 ✅ 차단 해제하기",
            callback_data=f"unban:{user.id}",
        )
    ]])
    await context.bot.send_message(
        chat.id, notice, parse_mode=ParseMode.HTML, reply_markup=keyboard
    )


async def on_unban_button(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    chat = update.effective_chat
    if not query or not chat:
        return

    _, user_id_str = query.data.split(":", 1)
    banned_user_id = int(user_id_str)
    name = context.bot_data.get("banned_names", {}).get(banned_user_id, "사용자")

    # 관리자만 해제 가능
    try:
        member = await chat.get_member(query.from_user.id)
        is_admin = member.status in (
            ChatMemberStatus.ADMINISTRATOR,
            ChatMemberStatus.OWNER,
        )
    except TelegramError:
        is_admin = False

    if not is_admin:
        await query.answer("⛔ 관리자만 차단을 해제할 수 있어요!", show_alert=True)
        return

    try:
        # only_if_banned=True: 이미 해제된 경우에도 에러 없이 통과
        await context.bot.unban_chat_member(
            chat.id, banned_user_id, only_if_banned=True
        )
    except TelegramError:
        logger.exception("차단 해제 실패")
        await query.answer("❌ 해제에 실패했어요. 봇 권한을 확인해 주세요.", show_alert=True)
        return

    await query.answer("✅ 차단이 해제되었습니다!")

    done = (
        "✅ <b>차단 해제 완료</b>\n"
        "━━━━━━━━━━━━━━━\n"
        f"👤 <b>사용자:</b> {user_mention(banned_user_id, name)}\n"
        f"🛡 <b>해제한 관리자:</b> "
        f"{user_mention(query.from_user.id, query.from_user.full_name)}\n\n"
        "<blockquote>다시 그룹에 참여할 수 있습니다. 환영해 주세요! 🎉</blockquote>"
    )
    await query.edit_message_text(done, parse_mode=ParseMode.HTML)


async def on_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.effective_message.reply_text(
        "🤖 <b>광고 차단 봇</b>이 켜져 있어요!\n"
        "━━━━━━━━━━━━━━━\n"
        "그룹에 저를 <b>관리자</b>(사용자 차단 + 메시지 삭제 권한)로 추가하면\n"
        "홍보글을 자동으로 감지해서 차단합니다. 🚫\n\n"
        "<blockquote>오탐 시 관리자가 버튼 한 번으로 즉시 해제할 수 있어요. 🔓</blockquote>",
        parse_mode=ParseMode.HTML,
    )


def main() -> None:
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", on_start))
    app.add_handler(CallbackQueryHandler(on_unban_button, pattern=r"^unban:"))
    app.add_handler(
        MessageHandler(
            (filters.TEXT | filters.CAPTION) & ~filters.COMMAND, on_message
        )
    )
    logger.info("봇 시작 (model=%s, threshold=%.2f)", OPENAI_MODEL, BAN_THRESHOLD)
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
