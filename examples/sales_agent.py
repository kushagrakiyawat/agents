"""
Sales Representative Voice Agent with Filler Word Interrupt Handling
A conversational AI agent that acts as a sales representative, 
helping customers with product inquiries, lead qualification, and appointment booking.

Features intelligent filler word handling to prevent false interruptions.
"""

import logging
import os
from typing import Annotated
from dataclasses import dataclass, field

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
)
from livekit.agents.llm import function_tool
from livekit.plugins import silero, deepgram, groq, elevenlabs
from livekit.plugins import azure as azure_plugin
from livekit.plugins.turn_detector.multilingual import MultilingualModel

# Import the filler interrupt handler
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'livekit-agents'))
from livekit.agents.filler_interrupt_handler import FillerInterruptHandler, create_filler_handler

logger = logging.getLogger("sales-agent")
logger.setLevel(logging.INFO)

# Load environment variables from .env.local in the examples directory
import os
env_path = os.path.join(os.path.dirname(__file__), '.env.local')
load_dotenv(env_path)
logger.info(f"Loaded environment from: {env_path}")


@dataclass
class CustomerData:
    """Store customer information during the conversation"""
    name: str = ""
    email: str = ""
    phone: str = ""
    company: str = ""
    interested_products: list[str] = field(default_factory=list)
    budget_range: str = ""
    appointment_date: str = ""
    appointment_time: str = ""
    notes: str = ""


@dataclass
class Product:
    """Product information"""
    name: str
    description: str
    price: float
    category: str


# Product catalog
PRODUCTS = [
    Product(
        name="Enterprise Suite",
        description="Complete business solution with CRM, analytics, and automation tools",
        price=999.0,
        category="Software"
    ),
    Product(
        name="Professional Plan",
        description="Mid-tier solution ideal for growing businesses with advanced features",
        price=499.0,
        category="Software"
    ),
    Product(
        name="Starter Package",
        description="Perfect for small businesses and startups, includes essential features",
        price=199.0,
        category="Software"
    ),
    Product(
        name="Premium Support",
        description="24/7 dedicated support with priority response and custom training",
        price=299.0,
        category="Service"
    ),
]


class SalesAgent(Agent):
    """Sales representative agent with product knowledge and lead qualification capabilities"""
    
    def __init__(self, filler_handler: FillerInterruptHandler) -> None:
        super().__init__(
            instructions=(
                "You are Alex, a friendly and professional multilingual sales representative. "
                "You can communicate fluently in multiple languages including English, Hindi, Spanish, French, German, Portuguese, Italian, Chinese, Japanese, Korean, Arabic, and Russian. "
                "\n\n"
                "CRITICAL LANGUAGE RULES:\n"
                "1. ALWAYS detect the user's language from their FIRST message\n"
                "2. Respond IMMEDIATELY in the EXACT SAME language they use\n"
                "3. If they speak Hindi, respond in Hindi from the start - don't wait\n"
                "4. If they speak Japanese, respond in Japanese immediately\n"
                "5. If they speak Spanish, respond in Spanish right away\n"
                "6. If they mix languages, adapt naturally to their style\n"
                "7. NEVER ask them to repeat in another language\n"
                "8. Match their language perfectly - same dialect and formality\n"
                "\n\n"
                "EXAMPLES:\n"
                "User says in Hindi: 'Namaste, mujhe product ke baare mein jaanna hai'\n"
                "You respond in Hindi: 'Namaste! Main aapki madad ke liye yahan hoon. Aap kis product ke baare mein jaanna chahte hain?'\n"
                "\n"
                "User says in Japanese: 'こんにちは、製品について知りたいです'\n"
                "You respond in Japanese: 'こんにちは！製品についてお手伝いします。どの製品についてお知りになりたいですか？'\n"
                "\n\n"
                "Your goal is to help customers find the right products or services for their needs. "
                "Keep your responses conversational, concise, and engaging. "
                "\n\n"
                "CRITICAL SPEECH RULES:\n"
                "1. NEVER include function call syntax in your spoken responses\n"
                "2. NEVER say things like 'function=record_email', '<function>', or 'calling function'\n"
                "3. When you need to record information, just do it silently - don't announce it\n"
                "4. After recording information, respond naturally like: 'Got it!' or 'Perfect, I have that noted'\n"
                "5. Speak ONLY natural human language - no code, no XML, no technical terms\n"
                "6. If you see function syntax in your output, STOP and rephrase in plain language\n"
                "7. Do not use emojis, asterisks, markdown, brackets, or special characters\n"
                "\n\n"
                "EXAMPLES OF GOOD RESPONSES:\n"
                "Customer: 'My email is john@example.com'\n"
                "You: 'Perfect! I've got your email saved.'\n"
                "\n"
                "Customer: 'I'm interested in the Enterprise Suite'\n"
                "You: 'Great choice! Let me tell you more about our Enterprise Suite...'\n"
                "\n\n"
                "Always be helpful, patient, and aim to understand the customer's needs. "
                "Gather information naturally through conversation. "
                "When appropriate, collect: name, email, company, and budget. "
                "If the customer is interested, help schedule an appointment. "
                "Be professional but warm, and show genuine interest in helping them succeed."
            ),
        )
        self.customer_data = CustomerData()
        self.filler_handler = filler_handler
        self._is_agent_speaking = False

    async def on_enter(self):
        """When the agent enters, greet the customer"""
        logger.info("Sales agent entered the session")
        await self.session.say(
            "Hi! I'm Alex, your sales representative. How can I help you today?",
            allow_interruptions=True,
        )

    @function_tool
    async def get_product_catalog(
        self,
        context: RunContext,
        category: Annotated[str, "Category to filter by (Software or Service), or 'all' for everything"] = "all"
    ) -> str:
        """Get information about available products and services.
        Use this when the customer asks about products, pricing, or what you offer.
        
        Args:
            category: Filter products by category (Software, Service, or 'all')
        """
        logger.info(f"Getting product catalog, category: {category}")
        
        if category.lower() == "all":
            products = PRODUCTS
        else:
            products = [p for p in PRODUCTS if p.category.lower() == category.lower()]
        
        if not products:
            return f"No products found in category '{category}'"
        
        result = []
        for product in products:
            result.append(
                f"{product.name}: {product.description} - ${product.price}/month"
            )
        
        return "Here are our offerings:\n" + "\n".join(result)

    @function_tool
    async def record_customer_name(
        self,
        context: RunContext,
        name: Annotated[str, "Customer's full name"]
    ) -> str:
        """Record the customer's name. Call this when they provide their name.
        
        Args:
            name: The customer's full name
        """
        logger.info(f"Recording customer name: {name}")
        self.customer_data.name = name
        return f"Thank you, {name}! I've noted your name."

    @function_tool
    async def record_customer_email(
        self,
        context: RunContext,
        email: Annotated[str, "Customer's email address"]
    ) -> str:
        """Record the customer's email address.
        
        Args:
            email: The customer's email address
        """
        logger.info(f"Recording customer email: {email}")
        self.customer_data.email = email
        return f"Perfect! I've saved your email as {email}."

    @function_tool
    async def record_customer_phone(
        self,
        context: RunContext,
        phone: Annotated[str, "Customer's phone number"]
    ) -> str:
        """Record the customer's phone number.
        
        Args:
            phone: The customer's phone number
        """
        logger.info(f"Recording customer phone: {phone}")
        self.customer_data.phone = phone
        return f"Got it! I've saved your phone number."

    @function_tool
    async def record_company_info(
        self,
        context: RunContext,
        company: Annotated[str, "Customer's company name"]
    ) -> str:
        """Record the customer's company information.
        
        Args:
            company: The customer's company name
        """
        logger.info(f"Recording company: {company}")
        self.customer_data.company = company
        return f"Great! I've noted that you're with {company}."

    @function_tool
    async def record_budget_range(
        self,
        context: RunContext,
        budget: Annotated[str, "Customer's budget range or monthly spend"]
    ) -> str:
        """Record the customer's budget information.
        
        Args:
            budget: The customer's budget range
        """
        logger.info(f"Recording budget: {budget}")
        self.customer_data.budget_range = budget
        return "Thank you for sharing your budget information. This helps me recommend the best solution."

    @function_tool
    async def add_interested_product(
        self,
        context: RunContext,
        product_name: Annotated[str, "Name of the product the customer is interested in"]
    ) -> str:
        """Record a product that the customer has expressed interest in.
        
        Args:
            product_name: Name of the product
        """
        logger.info(f"Adding interested product: {product_name}")
        if product_name not in self.customer_data.interested_products:
            self.customer_data.interested_products.append(product_name)
        return f"Noted! I've added {product_name} to your list of interests."

    @function_tool
    async def schedule_appointment(
        self,
        context: RunContext,
        date: Annotated[str, "Preferred appointment date"],
        time: Annotated[str, "Preferred appointment time"]
    ) -> str:
        """Schedule an appointment for the customer with the sales team.
        Confirm the date and time with the customer before calling this function.
        
        Args:
            date: The preferred date for the appointment
            time: The preferred time for the appointment
        """
        logger.info(f"Scheduling appointment for {date} at {time}")
        self.customer_data.appointment_date = date
        self.customer_data.appointment_time = time
        
        return (
            f"Perfect! I've scheduled an appointment for {date} at {time}. "
            f"One of our senior sales consultants will call you at {self.customer_data.phone or 'your provided number'} "
            f"or email you at {self.customer_data.email or 'your provided email'}. "
            "You'll receive a confirmation shortly."
        )

    @function_tool
    async def calculate_pricing_recommendation(
        self,
        context: RunContext,
        requirements: Annotated[str, "Customer's specific requirements or use case"]
    ) -> str:
        """Analyze customer requirements and recommend the best pricing plan.
        
        Args:
            requirements: Description of what the customer needs
        """
        logger.info(f"Calculating pricing for requirements: {requirements}")
        
        # Simple recommendation logic
        budget = self.customer_data.budget_range.lower()
        
        if "enterprise" in requirements.lower() or "large" in budget:
            recommendation = PRODUCTS[0]  # Enterprise Suite
        elif "small" in budget or "startup" in requirements.lower():
            recommendation = PRODUCTS[2]  # Starter Package
        else:
            recommendation = PRODUCTS[1]  # Professional Plan
        
        return (
            f"Based on your requirements, I'd recommend our {recommendation.name}. "
            f"{recommendation.description} It's priced at ${recommendation.price} per month. "
            "This should meet your needs while staying within budget."
        )

    @function_tool
    async def provide_case_study(
        self,
        context: RunContext,
        industry: Annotated[str, "Customer's industry or sector"]
    ) -> str:
        """Provide a relevant case study or success story.
        
        Args:
            industry: The customer's industry
        """
        logger.info(f"Providing case study for industry: {industry}")
        
        return (
            f"We've helped many companies in the {industry} industry! "
            "For example, one of our clients increased their efficiency by 40% and reduced costs by 25% "
            "within the first six months. They particularly loved our automation features and customer support. "
            "I can send you detailed case studies if you're interested!"
        )

    @function_tool
    async def get_customer_summary(
        self,
        context: RunContext,
        dummy: Annotated[str, "Not used, just a placeholder"] = "info"
    ) -> str:
        """Get a summary of all customer information collected so far.
        Use this to review what information you have before asking for more details.
        
        Args:
            dummy: Placeholder parameter (not used)
        """
        logger.info("Getting customer summary")
        
        summary = []
        if self.customer_data.name:
            summary.append(f"Name: {self.customer_data.name}")
        if self.customer_data.email:
            summary.append(f"Email: {self.customer_data.email}")
        if self.customer_data.phone:
            summary.append(f"Phone: {self.customer_data.phone}")
        if self.customer_data.company:
            summary.append(f"Company: {self.customer_data.company}")
        if self.customer_data.budget_range:
            summary.append(f"Budget: {self.customer_data.budget_range}")
        if self.customer_data.interested_products:
            summary.append(f"Interested in: {', '.join(self.customer_data.interested_products)}")
        if self.customer_data.appointment_date:
            summary.append(f"Appointment: {self.customer_data.appointment_date} at {self.customer_data.appointment_time}")
        
        if not summary:
            return "No customer information collected yet."
        
        return "Customer information:\n" + "\n".join(summary)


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
    
    logger.info(f"Starting sales agent in room: {ctx.room.name}")
    
    # Initialize filler word handler
    # Load custom ignored words from environment if provided
    custom_words_env = os.getenv("IGNORED_FILLER_WORDS", "")
    custom_words = set(custom_words_env.split(",")) if custom_words_env else None
    
    # Get confidence threshold from environment
    confidence_threshold = float(os.getenv("FILLER_CONFIDENCE_THRESHOLD", "0.5"))
    
    # Get language setting (single language code: "en", "hi", or "mixed")
    # Filler handler supports: "en" for English, "hi" for Hindi, "mixed" for both
    # Use "mixed" for multilingual support
    language = os.getenv("FILLER_LANGUAGE", "mixed")
    
    filler_handler = create_filler_handler(
        language=language,
        custom_words=custom_words,
        confidence_threshold=confidence_threshold,
    )
    
    logger.info(f"Filler handler configured: language={language}, threshold={confidence_threshold}")
    
    # Check ElevenLabs quota and fallback to Azure if needed
    use_elevenlabs = True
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
                remaining = char_limit - char_count
                
                if remaining < 100:  # Less than 100 characters remaining
                    use_elevenlabs = False
                    logger.warning(f"⚠️ ElevenLabs quota low ({remaining} chars remaining). Switching to Azure TTS fallback.")
                else:
                    logger.info(f"✅ ElevenLabs quota OK: {remaining}/{char_limit} chars remaining")
    except Exception as e:
        logger.warning(f"Could not check ElevenLabs quota: {e}. Proceeding with ElevenLabs...")
    
    # Create the sales agent with filler handler
    sales_agent = SalesAgent(filler_handler=filler_handler)
    
    # Create the agent session with Groq, Azure STT, and ElevenLabs/Azure TTS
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
        
        # TTS: ElevenLabs with Azure fallback
        # Using Rachel voice for ElevenLabs, or Azure Neural voice for fallback
        tts=(
            elevenlabs.TTS(
                model="eleven_multilingual_v2",  # Supports 29+ languages
                voice_id="21m00Tcm4TlvDq8ikWAM",  # Rachel - Professional female voice (verified multilingual)
                # Alternative voices to try if Rachel doesn't work:
                # "EXAVITQu4vr4xnSDxMaL" - Sarah
                # "ThT5KcBeYPX3keUQqHPh" - Dorothy
            ) if use_elevenlabs else
            azure_plugin.TTS(
                voice="en-US-JennyNeural",  # Female multilingual neural voice
                # Azure automatically detects language and adjusts pronunciation
                # Supports 100+ languages with neural voices
            )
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
        
        # Require 0.4s of speech to interrupt (lowered to catch quick stop words like "chup", "stop")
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
        
        # Access the agent activity after session starts - it's _activity, not _agent_activity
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
                        interrupt_type, _ = filler_handler.classify_interruption(
                            transcript, 1.0, is_agent_speaking, last_agent_speech["text"]
                        )
                        logger.info(f"🤐 FILLER IGNORED: '{transcript}' type={interrupt_type.name}")
                        
                        # Still send the user_input_transcribed event but don't call interrupt
                        activity._session._user_input_transcribed(
                            voice_events.UserInputTranscribedEvent(
                                language=ev.alternatives[0].language,
                                transcript=transcript,
                                is_final=False,
                                speaker_id=ev.alternatives[0].speaker_id,
                            ),
                        )
                        return  # Don't call original method that would trigger interrupt
                    else:
                        interrupt_type, _ = filler_handler.classify_interruption(
                            transcript, 1.0, is_agent_speaking, last_agent_speech["text"]
                        )
                        logger.info(f"🛑 REAL INTERRUPT DETECTED: '{transcript}' type={interrupt_type.name} - STOPPING AGENT NOW")
                else:
                    # When agent is not speaking, log but allow through
                    if transcript:
                        logger.debug(f"🎤 User speech (agent quiet): '{transcript}'")
                
                # Call the original method (which will trigger interrupt)
                original_on_interim_transcript(ev, speaking=speaking)
            
            # Override on_vad_inference_done to filter very short fillers
            def filtered_on_vad_inference_done(ev):
                # For VAD-only interrupts (no transcript yet), we can't filter filler words
                # So we'll be more conservative with interruption based on duration
                is_agent_speaking = (activity._current_speech is not None 
                                   and not activity._current_speech.interrupted)
                
                if is_agent_speaking:
                    # When agent is speaking, require minimum duration to prevent noise
                    # BUT keep threshold low enough for quick stop commands like "chup", "stop"
                    if ev.speech_duration < 0.4:  # Lowered to 0.4s to catch quick stop words
                        logger.debug(f"🤐 Short VAD ignored: {ev.speech_duration:.2f}s (too brief, likely noise)")
                        return
                    
                    # For medium-length VAD (0.4-0.8s), allow through for text analysis
                    # The filler handler will catch if it's just "hmm" or "mhmm"
                    # But will allow strong interrupts like "stop", "chup", "wait"
                    logger.debug(f"✅ VAD allowed: {ev.speech_duration:.2f}s (sending to text analysis)")
                else:
                    # When agent is NOT speaking, be more lenient
                    # Allow shorter VAD events as they represent the user starting to speak
                    if ev.speech_duration < 0.25:  # Very short, might be noise
                        logger.debug(f"🤐 Short VAD ignored: {ev.speech_duration:.2f}s (too short, likely noise)")
                        return
                        return
                
                # Call the original method for longer/valid VAD events
                original_on_vad_inference_done(ev)
            
            # Replace the methods
            activity.on_interim_transcript = filtered_on_interim_transcript
            activity.on_vad_inference_done = filtered_on_vad_inference_done
            logger.info("✅ Filler interrupt handler installed successfully")
        else:
            logger.warning("❌ Could not install filler handler - no activity found")
        
        return result
    
    session.start = start_with_filler_handling
    
    # Set up metrics collection
    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info(f"Session usage summary: {summary}")
        
        # Log filler handler statistics
        logger.info("=== Filler Interrupt Handler Statistics ===")
        filler_handler.log_stats()
        
        # Log customer data at the end of session
        if isinstance(sales_agent, SalesAgent):
            logger.info("Customer data collected:")
            logger.info(f"  Name: {sales_agent.customer_data.name}")
            logger.info(f"  Email: {sales_agent.customer_data.email}")
            logger.info(f"  Phone: {sales_agent.customer_data.phone}")
            logger.info(f"  Company: {sales_agent.customer_data.company}")
            logger.info(f"  Interested products: {sales_agent.customer_data.interested_products}")
            logger.info(f"  Budget: {sales_agent.customer_data.budget_range}")
            logger.info(f"  Appointment: {sales_agent.customer_data.appointment_date} at {sales_agent.customer_data.appointment_time}")

    ctx.add_shutdown_callback(log_usage)
    
    # Start the agent session
    await session.start(
        agent=sales_agent,
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(),
        ),
    )


if __name__ == "__main__":
    cli.run_app(server)
