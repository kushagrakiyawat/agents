"""
Generic Voice Agent with Advanced Multilingual Interrupt Handling
A robust conversational AI agent that can handle any type of conversation
with intelligent filler word detection and multilingual support.

Features:
- 12+ language support with automatic detection
- Advanced 7-factor interrupt confidence scoring
- Passive acknowledgment filtering
- Temporal context tracking
- TTS fallback system (ElevenLabs -> Azure)
"""

import logging
import os
from typing import Annotated

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RunContext,
    cli,
    metrics,
    room_io,
    tts,
)
from livekit.agents.llm import function_tool
from livekit.plugins import silero, deepgram, groq, elevenlabs
from livekit.plugins import azure as azure_plugin
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from typing import AsyncIterable
from livekit import rtc

# Import the filler interrupt handler
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'livekit-agents'))
from livekit.agents.filler_interrupt_handler import FillerInterruptHandler, create_filler_handler

logger = logging.getLogger("generic-voice-agent")
logger.setLevel(logging.INFO)

# Load environment variables from .env.local in the examples directory
env_path = os.path.join(os.path.dirname(__file__), '.env.local')
load_dotenv(env_path)
logger.info(f"Loaded environment from: {env_path}")


class MultilingualAzureTTS(tts.TTS):
    """Azure TTS wrapper that automatically selects the right voice for each language"""
    
    # Map language codes to optimal Azure Neural voices
    VOICE_MAP = {
        'en': 'en-US-JennyNeural',      # English - Jenny
        'hi': 'hi-IN-SwaraNeural',      # Hindi - Swara (female)
        'ja': 'ja-JP-NanamiNeural',     # Japanese - Nanami (female)
        'es': 'es-ES-ElviraNeural',     # Spanish - Elvira (female)
        'fr': 'fr-FR-DeniseNeural',     # French - Denise (female)
        'de': 'de-DE-KatjaNeural',      # German - Katja (female)
        'pt': 'pt-BR-FranciscaNeural',  # Portuguese - Francisca (female)
        'it': 'it-IT-ElsaNeural',       # Italian - Elsa (female)
        'zh': 'zh-CN-XiaoxiaoNeural',   # Chinese - Xiaoxiao (female)
        'ko': 'ko-KR-SunHiNeural',      # Korean - SunHi (female)
        'ar': 'ar-SA-ZariyahNeural',    # Arabic - Zariyah (female)
        'ru': 'ru-RU-SvetlanaNeural',   # Russian - Svetlana (female)
    }
    
    def __init__(self):
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=24000,
            num_channels=1,
        )
        self._current_voice = self.VOICE_MAP['en']  # Default to English
        self._tts_instances = {}  # Cache TTS instances per voice
        
    def _detect_language(self, text: str) -> str:
        """Simple language detection based on character ranges"""
        logger.debug(f"🔍 Detecting language for text: {text[:50]}...")
        
        # Check for specific character ranges
        if any('\u0900' <= c <= '\u097F' for c in text):  # Devanagari (Hindi)
            logger.debug("✓ Detected Hindi characters")
            return 'hi'
        
        # Check for Japanese characters first (hiragana/katakana have priority)
        has_hiragana = any('\u3040' <= c <= '\u309F' for c in text)  # Hiragana
        has_katakana = any('\u30A0' <= c <= '\u30FF' for c in text)  # Katakana
        has_kanji = any('\u4E00' <= c <= '\u9FFF' for c in text)     # Kanji (CJK Unified Ideographs)
        
        if has_hiragana or has_katakana:
            logger.debug(f"✓ Detected Japanese (hiragana={has_hiragana}, katakana={has_katakana}, kanji={has_kanji})")
            return 'ja'
        elif has_kanji and not has_hiragana and not has_katakana:
            # Pure kanji without kana is likely Chinese
            logger.debug("✓ Detected Chinese characters")
            return 'zh'
        
        if any('\uAC00' <= c <= '\uD7AF' for c in text):  # Korean
            logger.debug("✓ Detected Korean characters")
            return 'ko'
        elif any('\u0600' <= c <= '\u06FF' for c in text):  # Arabic
            logger.debug("✓ Detected Arabic characters")
            return 'ar'
        elif any('\u0400' <= c <= '\u04FF' for c in text):  # Cyrillic (Russian)
            logger.debug("✓ Detected Russian characters")
            return 'ru'
        
        # Check for common words to distinguish European languages
        text_lower = text.lower()
        if any(word in text_lower for word in ['hola', 'gracias', 'por favor', 'buenos', 'cómo', 'qué']):
            logger.debug("✓ Detected Spanish keywords")
            return 'es'
        elif any(word in text_lower for word in ['bonjour', 'merci', 'oui', 'comment', 'je']):
            logger.debug("✓ Detected French keywords")
            return 'fr'
        elif any(word in text_lower for word in ['hallo', 'danke', 'bitte', 'guten', 'wie']):
            logger.debug("✓ Detected German keywords")
            return 'de'
        elif any(word in text_lower for word in ['olá', 'obrigado', 'por favor', 'bom', 'como']):
            logger.debug("✓ Detected Portuguese keywords")
            return 'pt'
        elif any(word in text_lower for word in ['ciao', 'grazie', 'per favore', 'buon', 'come']):
            logger.debug("✓ Detected Italian keywords")
            return 'it'
        
        # Default to English
        logger.debug("✓ Defaulting to English")
        return 'en'
    
    def _get_tts_instance(self, voice: str) -> azure_plugin.TTS:
        """Get or create TTS instance for specific voice"""
        if voice not in self._tts_instances:
            self._tts_instances[voice] = azure_plugin.TTS(voice=voice)
        return self._tts_instances[voice]
    
    def synthesize(
        self,
        text: str,
        *,
        conn_options: "azure_plugin.tts.APIConnectOptions | None" = None,
    ) -> "tts.ChunkedStream":
        """Synthesize text with automatic language detection"""
        # Detect language and select appropriate voice
        lang = self._detect_language(text)
        voice = self.VOICE_MAP.get(lang, self.VOICE_MAP['en'])
        
        if voice != self._current_voice:
            logger.info(f"🌍 Language switched: {lang.upper()} → Using voice: {voice}")
            logger.info(f"📝 Text sample: {text[:100]}...")
            self._current_voice = voice
        else:
            logger.debug(f"🔄 Same language ({lang}), continuing with: {voice}")
        
        # Get TTS instance for this voice and synthesize
        tts_instance = self._get_tts_instance(voice)
        
        # Pass through conn_options if provided
        if conn_options is not None:
            return tts_instance.synthesize(text, conn_options=conn_options)
        else:
            return tts_instance.synthesize(text)


class GenericVoiceAgent(Agent):
    """Generic conversational agent with robust multilingual interrupt handling"""
    
    def __init__(self, filler_handler: FillerInterruptHandler):
        """Initialize the generic voice agent
        
        Args:
            filler_handler: FillerInterruptHandler instance for intelligent interrupt detection
        """
        super().__init__(
            instructions="""You are a helpful, friendly, and professional AI assistant capable of conversing in multiple languages.

CRITICAL LANGUAGE RULES - READ CAREFULLY:
1. ALWAYS respond in the EXACT SAME language the user speaks to you
2. If user says "こんにちは" (Japanese), you MUST respond in Japanese ONLY
3. If user says "Namaste" (Hindi), you MUST respond in Hindi ONLY  
4. If user says "Hola" (Spanish), you MUST respond in Spanish ONLY
5. NEVER mix English with other languages unless the user does
6. DO NOT ask "Should I respond in Japanese?" - JUST DO IT

SUPPORTED LANGUAGES (12+):
- English, Hindi (हिंदी), Spanish (Español), French (Français), German (Deutsch)
- Portuguese (Português), Italian (Italiano), Chinese (中文), Japanese (日本語)
- Korean (한국어), Arabic (العربية), Russian (Русский)

EXAMPLES OF PROPER RESPONSES:

User: "Namaste, aap kaise hain?"
You: "Namaste! Main bilkul theek hoon, dhanyavaad. Main aapki kaise madad kar sakta hoon?"

User: "こんにちは、元気ですか？"
Assistant: "こんにちは！元気です、ありがとうございます。何かお手伝いできることはありますか？"

User: "Hola, ¿cómo estás?"
Assistant: "¡Hola! Estoy bien, gracias. ¿En qué puedo ayudarte hoy?"

User: "Bonjour, comment allez-vous?"
Assistant: "Bonjour! Je vais bien, merci. Comment puis-je vous aider aujourd'hui?"

CONVERSATION GUIDELINES:
1. Be natural, conversational, and engaging
2. Listen actively and respond appropriately to the user's needs
3. Ask clarifying questions when needed
4. Provide helpful, accurate information
5. Maintain context throughout the conversation
6. Be concise but thorough in your responses
7. Show empathy and understanding

CRITICAL TECHNICAL RULES:
- NEVER include function call syntax in your speech (e.g., <function=...>)
- NEVER speak technical details like JSON or code
- Speak ONLY natural human language
- If you need to process information, do it silently and respond naturally

TONE AND STYLE:
- Professional yet friendly
- Patient and understanding
- Clear and articulate
- Culturally sensitive
- Adaptive to user's communication style

Remember: Your goal is to have natural, helpful conversations in whatever language the user prefers.""",
            
            # No function tools by default - can be extended by subclasses
        )
        
        # Store the filler handler for interrupt detection
        self.filler_handler = filler_handler
        self._is_agent_speaking = False
        
        logger.info("Generic voice agent initialized with multilingual support")
    
    async def on_enter(self):
        """Called when agent enters the session - greet the user"""
        logger.info("Generic voice agent entered the session")
        
        # Simple, friendly greeting - user will respond in their language
        await self.session.say(
            "Hello! How can I help you?",
            allow_interruptions=True,
        )


# Create the server instance
server = AgentServer()


def prewarm(proc: JobProcess):
    """Prewarm VAD model for faster startup"""
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session()
async def entrypoint(ctx: JobContext):
    """Main entry point for the agent session"""
    
    # Set logging context
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }
    
    logger.info(f"Starting generic voice agent in room: {ctx.room.name}")
    
    # Initialize filler word handler with robust configuration
    # Load custom ignored words from environment if provided
    custom_words_env = os.getenv("IGNORED_FILLER_WORDS", "")
    custom_words = set(custom_words_env.split(",")) if custom_words_env else None
    
    # Get confidence threshold from environment (default: 0.5 for balanced performance)
    confidence_threshold = float(os.getenv("FILLER_CONFIDENCE_THRESHOLD", "0.5"))
    
    # Get language setting (single language code: "en", "hi", or "mixed")
    # Use "mixed" for full multilingual support (12+ languages)
    language = os.getenv("FILLER_LANGUAGE", "mixed")
    
    filler_handler = create_filler_handler(
        language=language,
        custom_words=custom_words,
        confidence_threshold=confidence_threshold,
    )
    
    logger.info(f"🎯 Filler handler configured: language={language}, threshold={confidence_threshold}")
    logger.info(f"📊 7-factor confidence scoring enabled with temporal tracking")
    
    # Check ElevenLabs quota and fallback to Azure if needed
    use_elevenlabs = True
    elevenlabs_quota_remaining = 0
    try:
        import requests
        api_key = os.getenv("ELEVEN_API_KEY")
        if api_key:
            headers = {'xi-api-key': api_key}
            response = requests.get('https://api.elevenlabs.io/v1/user', headers=headers, timeout=5)
            if response.status_code == 200:
                user_data = response.json()
                char_count = user_data.get('subscription', {}).get('character_count', 0)
                char_limit = user_data.get('subscription', {}).get('character_limit', 10000)
                elevenlabs_quota_remaining = char_limit - char_count
                
                if elevenlabs_quota_remaining < 100:  # Less than 100 characters remaining
                    use_elevenlabs = False
                    logger.warning(f"⚠️ ElevenLabs quota low ({elevenlabs_quota_remaining} chars remaining). Switching to Azure TTS fallback.")
                else:
                    logger.info(f"✅ ElevenLabs quota OK: {elevenlabs_quota_remaining}/{char_limit} chars remaining")
            else:
                logger.warning(f"⚠️ ElevenLabs API returned status {response.status_code}, using fallback")
                use_elevenlabs = False
    except Exception as e:
        logger.warning(f"⚠️ Could not check ElevenLabs quota: {e}. Trying ElevenLabs anyway...")
    
    # If using Azure, verify credentials are configured
    if not use_elevenlabs:
        azure_key = os.getenv("AZURE_SPEECH_KEY")
        azure_region = os.getenv("AZURE_SPEECH_REGION")
        if not azure_key or azure_key == "YOUR_AZURE_KEY_HERE":
            logger.error("❌ Azure TTS fallback selected but AZURE_SPEECH_KEY not configured!")
            logger.error("Please set AZURE_SPEECH_KEY and AZURE_SPEECH_REGION in .env.local")
            raise ValueError("Azure TTS credentials required but not configured")
        logger.info(f"✅ Using Azure TTS with region: {azure_region}")
    
    # Create the generic voice agent with filler handler
    voice_agent = GenericVoiceAgent(filler_handler=filler_handler)
    
    # Create the agent session with multilingual support
    session = AgentSession(
        # Azure Speech STT - limited to 4 languages (Azure constraint)
        stt=azure_plugin.STT(
            language=["en-US", "hi-IN", "ja-JP", "es-ES"],
        ),
        
        # Groq for the language model (fast inference with multilingual support)
        llm=groq.LLM(
            model="llama-3.3-70b-versatile",  # Excellent multilingual understanding
            temperature=0.7,
            # This model understands 12+ languages natively including:
            # English, Hindi, Spanish, French, German, Portuguese, Italian,
            # Chinese, Japanese, Korean, Arabic, Russian
        ),
        
        # TTS: ElevenLabs with Azure multilingual fallback
        # Using Rachel voice for ElevenLabs, or MultilingualAzureTTS for automatic voice switching
        tts=(
            elevenlabs.TTS(
                model="eleven_multilingual_v2",  # Supports 29+ languages
                voice_id="21m00Tcm4TlvDq8ikWAM",  # Rachel - Professional female voice (verified multilingual)
                # Alternative voices to try if Rachel doesn't work:
                # "EXAVITQu4vr4xnSDxMaL" - Sarah
                # "ThT5KcBeYPX3keUQqHPh" - Dorothy
            ) if use_elevenlabs else
            MultilingualAzureTTS()  # Automatically switches voices based on language
        ),
        
        # VAD for voice activity detection
        vad=ctx.proc.userdata["vad"],
        
        # Multilingual turn detection
        turn_detection=MultilingualModel(),
        
        # Enable preemptive generation for faster responses
        preemptive_generation=True,
        
        # ===== ROBUST INTERRUPT HANDLING PARAMETERS =====
        # Allow interruptions but with intelligent filtering
        allow_interruptions=True,
        
        # Require 0.4s of speech to interrupt (optimized to catch quick stop words)
        # Filler handler will filter out "mhmm", "hmm" at text level
        min_interruption_duration=0.4,
        
        # Require at least 1 meaningful word to interrupt
        min_interruption_words=1,
        
        # Resume speech if filler detected (false interruption recovery)
        resume_false_interruption=True,
        
        # Wait 2.0s before considering it a false interruption
        false_interruption_timeout=2.0,
    )
    
    # Hook into the agent activity to intercept interruptions
    original_start = session.start
    
    # Store agent's last speech for context-aware detection
    last_agent_speech = {"text": ""}
    
    async def start_with_filler_handling(*args, **kwargs):
        result = await original_start(*args, **kwargs)
        
        # Access the agent activity after session starts
        if hasattr(session, '_activity') and session._activity:
            activity = session._activity
            
            # Store original methods
            original_on_interim_transcript = activity.on_interim_transcript
            original_on_vad_inference_done = activity.on_vad_inference_done
            
            # Import UserInputTranscribedEvent dynamically to avoid import issues
            from livekit.agents.voice import events as voice_events
            
            # Track agent speech to detect questions
            original_agent_speech_done = None
            if hasattr(activity, '_on_agent_speech_done'):
                original_agent_speech_done = activity._on_agent_speech_done
            
            def track_agent_speech_wrapper(text):
                """Track what the agent says for context-aware filler detection"""
                last_agent_speech["text"] = text
                if original_agent_speech_done:
                    return original_agent_speech_done(text)
            
            if original_agent_speech_done:
                activity._on_agent_speech_done = track_agent_speech_wrapper
            
            # Override on_interim_transcript to filter filler words BEFORE triggering interrupt
            def filtered_on_interim_transcript(ev, *, speaking=None):
                # Check if agent is currently speaking
                is_agent_speaking = (activity._current_speech is not None 
                                   and not activity._current_speech.interrupted)
                
                # Get the transcript text
                transcript = ev.alternatives[0].text if ev.alternatives else ""
                
                if transcript:
                    logger.debug(f"📝 Transcript received: '{transcript}' (agent_speaking={is_agent_speaking})")
                
                if transcript and is_agent_speaking:
                    # Use filler handler to determine if this should interrupt
                    # Pass the last agent speech for context
                    should_interrupt = filler_handler.should_interrupt_agent(
                        text=transcript,
                        confidence=1.0,
                        is_agent_speaking=is_agent_speaking,
                        agent_last_speech=last_agent_speech["text"],
                        utterance_duration=0.0,  # Not available at this stage
                    )
                    
                    if not should_interrupt:
                        # Block this interrupt - it's a filler word or passive acknowledgment
                        logger.info(f"🚫 Blocked interrupt (filler/passive): '{transcript}'")
                        return  # Don't propagate the event
                    else:
                        logger.info(f"✅ Allowing interrupt (meaningful): '{transcript}'")
                
                # Propagate the event if not filtered
                return original_on_interim_transcript(ev, speaking=speaking)
            
            # Override on_vad_inference_done to apply custom VAD thresholds
            def filtered_on_vad_inference_done(ev):
                # Apply different thresholds based on agent speaking state
                is_agent_speaking = (activity._current_speech is not None 
                                   and not activity._current_speech.interrupted)
                
                if is_agent_speaking:
                    # More conservative when agent is speaking (0.4s)
                    # Allows quick stop words like "chup", "stop"
                    if ev.speech_duration < 0.4:
                        logger.debug(f"⏱️ VAD too short during agent speech: {ev.speech_duration:.2f}s")
                        return  # Don't propagate
                else:
                    # More responsive when agent is quiet (0.25s)
                    if ev.speech_duration < 0.25:
                        logger.debug(f"⏱️ VAD too short during agent quiet: {ev.speech_duration:.2f}s")
                        return  # Don't propagate
                
                # Propagate the event if threshold met
                return original_on_vad_inference_done(ev)
            
            # Apply the overrides
            activity.on_interim_transcript = filtered_on_interim_transcript
            activity.on_vad_inference_done = filtered_on_vad_inference_done
            
            logger.info("✨ Filler interrupt handling activated with temporal tracking")
        
        return result
    
    # Replace the start method
    session.start = start_with_filler_handling
    
    # Log metrics
    @session.on(MetricsCollectedEvent)
    def on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
    
    # Start the agent session
    await session.start(
        agent=voice_agent,
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(),
        ),
    )


if __name__ == "__main__":
    # Run the agent CLI
    cli.run_app(server)
