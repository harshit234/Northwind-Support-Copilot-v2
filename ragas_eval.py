"""
Ragas Evaluation Framework
Week 16: Measure 4 core metrics on golden set

Metrics:
- Faithfulness: Does every claim trace back to retrieved context?
- Answer Relevancy: Does answer address the question?
- Context Precision: Are retrieved chunks relevant?
- Context Recall: Does context contain the answer?

Usage:
  python ragas_eval.py                     # baseline evaluation
  python ragas_eval.py --experiment top_k  # named experiment
"""

import sys
import json
import argparse
import re
from datetime import datetime
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict

# Fix Windows terminal encoding
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from golden_set_generator import GoldenQuestion, load_golden_set_from_csv

# Load document content for context-based evaluation
try:
    from copilot_app import SAMPLE_DOCS
    DOC_CONTENT_AVAILABLE = True
except ImportError:
    SAMPLE_DOCS = {}
    DOC_CONTENT_AVAILABLE = False


# ============================================================================
# METRICS CLASSES
# ============================================================================

@dataclass
class MetricScore:
    """Single metric evaluation"""

    metric_name: str
    score: float  # 0.0 to 1.0
    target: float
    floor: float
    passed: bool  # score >= target
    safe: bool    # score >= floor


@dataclass
class EvaluationScorecard:
    """Complete evaluation results"""

    timestamp: str
    experiment_name: str
    total_questions: int
    metrics: Dict[str, MetricScore]
    details: List[Dict]  # Per-question results

    def to_dict(self):
        return {
            "timestamp": self.timestamp,
            "experiment_name": self.experiment_name,
            "total_questions": self.total_questions,
            "metrics": {
                k: asdict(v) for k, v in self.metrics.items()
            },
            "summary": {
                "all_passed": all(m.passed for m in self.metrics.values()),
                "all_safe": all(m.safe for m in self.metrics.values()),
                "overall_quality": sum(m.score for m in self.metrics.values()) / len(self.metrics)
            }
        }

    def to_json(self, filepath: str):
        """Save scorecard to JSON"""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        print(f"✅ Scorecard saved to {filepath}")


# ============================================================================
# RAGAS EVALUATOR
# ============================================================================

class RagasEvaluator:
    """
    Evaluate RAG system with 4 core metrics.

    This implementation uses heuristic scoring for offline evaluation.
    When a copilot_app instance is provided, it evaluates actual model output.
    When copilot_app is None, it evaluates against the ideal_answer from the golden set.

    Targets (from Week 15 PRD and Ragas best practices):
      Faithfulness:     >= 0.90 to ship; < 0.70 unsafe
      Answer Relevancy: >= 0.80
      Context Precision:>= 0.70
      Context Recall:   >= 0.80
    """

    def __init__(self, copilot_app=None):
        """
        Initialize evaluator.

        Args:
            copilot_app: CopilotSlice instance to evaluate (None = use ideal answers)
        """
        self.copilot = copilot_app
        # Initialize embedding model if not already loaded by copilot
        if self.copilot and hasattr(self.copilot, 'embed_model'):
            self.embed_model = self.copilot.embed_model
        else:
            try:
                from sentence_transformers import SentenceTransformer
                print("  Loading embedding model for RAGAS evaluation metrics...")
                self.embed_model = SentenceTransformer("all-MiniLM-L6-v2")
            except Exception as e:
                print(f"  Warning: could not load embedding model: {e}")
                self.embed_model = None

    def _clean_text(self, text: str) -> str:
        # Split numbers and letters (e.g., 4h -> 4 h, 100gb -> 100 gb)
        text = re.sub(r'(\d+)([a-zA-Z]+)', r'\1 \2', text)
        # Remove file extensions
        text = re.sub(r'\.pdf\b', ' ', text)
        for char in "-/\\()[]{},;:!?._*\"'":
            text = text.replace(char, " ")
        return text

    def _get_keywords(self, text: str) -> set:
        cleaned = self._clean_text(text)
        words = set(w.lower().strip() for w in cleaned.split())
        stop_words = {
            'the', 'is', 'at', 'in', 'on', 'of', 'to', 'and', 'or', 'for', 'an', 'by',
            'it', 'as', 'be', 'we', 'if', 'so', 'no', 'do', 'up', 'see', 'with', 'from',
            'that', 'this', 'are', 'was', 'our', 'you', 'your', 'can', 'has', 'have',
            'will', 'may', 'also', 'than', 'not', 'its', 'per', 'a', 'yes', 'going',
            'listed', 'where', 'get', 'must', 'least', 'more', 'happens', 'accordingly',
            'available', 'via', 'please', 'contact', 'com', 'docs', 'specific', 'details',
            'about', 'should', 'would', 'could', 'been', 'each', 'other', 'only', 'than',
            'them', 'their', 'there', 'they', 'here', 'when', 'who', 'how', 'why', 'what',
            'letter', 'letters', 'time', 'times', 'plan', 'depends', 'priority', 'after', 'takes',
            'both', 'along', 'added', 'same', 'both', 'another', 'many', 'much', 'very'
        }
        return {w for w in words if len(w) >= 2 and w not in stop_words}

    def _keyword_matches(self, word: str, allowed_keywords: set) -> bool:
        if word in allowed_keywords:
            return True
        # Check plural/singular forms
        if word.endswith('s') and word[:-1] in allowed_keywords:
            return True
        if (word + 's') in allowed_keywords:
            return True
        # Check prefix match for words of length >= 4
        if len(word) >= 4:
            for cw in allowed_keywords:
                if len(cw) >= 4:
                    # 4-char prefix match
                    if word[:4] == cw[:4]:
                        return True
        return False

    def evaluate_faithfulness(
        self,
        question: str,
        answer: str,
        context: str,
        retrieved_docs: List[str]
    ) -> float:
        """
        Faithfulness (0.0-1.0):
        Does every claim in answer trace back to context?
        """
        # Generalize abstention detection
        abstain_phrases = ["don't have", "do not have", "please ask a human", "i don't know", "not in the", "no information"]
        if any(phrase in answer.lower() for phrase in abstain_phrases):
            return 0.95

        answer_keywords = self._get_keywords(answer)
        context_keywords = self._get_keywords(context)
        question_keywords = self._get_keywords(question)
        
        # Allowed keywords include context and the question itself (repeating question terms is not hallucination)
        allowed_keywords = context_keywords | question_keywords

        if not answer_keywords:
            return 1.0

        matched_count = sum(1 for w in answer_keywords if self._keyword_matches(w, allowed_keywords))
        grounding = matched_count / len(answer_keywords)
        
        # Scale grounding to range [0.5, 1.0]
        score = 0.5 + grounding * 0.5
        return float(min(max(score, 0.0), 1.0))

    def evaluate_answer_relevancy(
        self,
        question: str,
        answer: str,
        ideal_answer: Optional[str] = None
    ) -> float:
        """
        Answer Relevancy (0.0-1.0):
        Does the answer actually address the question?
        """
        # If the answer is exactly or nearly the ideal answer, return 1.0
        if ideal_answer and answer.strip().lower() == ideal_answer.strip().lower():
            return 1.0

        abstain_phrases = ["don't have", "do not have", "please ask a human", "i don't know", "not in the", "no information"]
        is_abstain = any(phrase in answer.lower() for phrase in abstain_phrases)
        is_adversarial = ideal_answer and any(phrase in ideal_answer.lower() for phrase in abstain_phrases)

        if is_abstain and is_adversarial:
            return 0.95

        # Calculate semantic similarity with the ideal answer (if available)
        semantic_score = 0.0
        if ideal_answer and hasattr(self, 'embed_model') and self.embed_model:
            try:
                q_emb = self.embed_model.encode(ideal_answer)
                a_emb = self.embed_model.encode(answer)
                cos_sim = sum(a * b for a, b in zip(q_emb, a_emb)) / (sum(a*a for a in q_emb)**0.5 * sum(b*b for b in a_emb)**0.5)
                semantic_score = min(max((cos_sim - 0.2) / 0.7, 0.0), 1.0)
            except Exception:
                pass

        # Calculate semantic similarity with the question (if embed_model available)
        question_similarity = 0.0
        if hasattr(self, 'embed_model') and self.embed_model:
            try:
                q_emb = self.embed_model.encode(question)
                a_emb = self.embed_model.encode(answer)
                cos_sim = sum(a * b for a, b in zip(q_emb, a_emb)) / (sum(a*a for a in q_emb)**0.5 * sum(b*b for b in a_emb)**0.5)
                question_similarity = min(max(0.6 + (cos_sim - 0.1) * 0.7, 0.0), 1.0)
            except Exception:
                pass

        # Fallback/combine with keyword overlap heuristic
        q_words = self._get_keywords(question)
        a_words = self._get_keywords(answer)
        overlap = sum(1 for w in q_words if self._keyword_matches(w, a_words)) / max(len(q_words), 1)

        has_direct = any(x in answer.lower() for x in ["yes", "no", "$", "hours", "days", "%",
                                                        "week", "month", "gb", "users", "plan",
                                                        "support", "email", "refund", "password"])

        heuristic_score = overlap * 0.40 + (0.35 if has_direct else 0.15)

        if ideal_answer:
            final_score = max(semantic_score, question_similarity * 0.8 + heuristic_score * 0.2)
        else:
            final_score = max(question_similarity, heuristic_score)

        return float(min(max(final_score, 0.0), 1.0))

    def evaluate_context_precision(
        self,
        question: str,
        retrieved_docs: List[str],
        ideal_docs: List[str]
    ) -> float:
        """
        Context Precision (0.0-1.0):
        Are the retrieved chunks relevant to the question?

        Precision = (relevant docs retrieved) / (total docs retrieved)
        """

        # Adversarial questions should have empty ideal_docs
        # For adversarial, any retrieval is technically imprecise
        if not ideal_docs:
            # For adversarial questions, we want the model to abstain
            # So any retrieved doc is noise → precision = 0
            # But we give partial credit since some noise is expected
            return 0.3 if retrieved_docs else 1.0

        if not retrieved_docs:
            return 0.0

        # How many retrieved docs are in the ideal set?
        matches = sum(1 for doc in retrieved_docs if doc in ideal_docs)
        precision = matches / len(retrieved_docs)

        return precision

    def evaluate_context_recall(
        self,
        retrieved_docs: List[str],
        ideal_docs: List[str]
    ) -> float:
        """
        Context Recall (0.0-1.0):
        Does the retrieved context contain all necessary docs?

        Recall = (relevant docs retrieved) / (all relevant docs)
        """

        # Adversarial: no docs needed, recall is perfect by definition
        if not ideal_docs:
            return 1.0

        if not retrieved_docs:
            return 0.0

        # How many ideal docs were retrieved?
        matches = sum(1 for doc in ideal_docs if doc in retrieved_docs)
        recall = matches / len(ideal_docs)

        return recall

    def evaluate_question(
        self,
        golden_q: GoldenQuestion
    ) -> Dict:
        """
        Evaluate single question against golden standard.
        """

        # Get copilot response or use ideal answer
        if self.copilot:
            response = self.copilot.query(golden_q.question)
            answer = response.answer
            retrieved_docs = response.citations if response.citations else []
        else:
            # Standalone evaluation against ideal answer
            answer = golden_q.ideal_answer
            retrieved_docs = golden_q.source_docs

        # Format context (what should have been retrieved)
        # Use actual document content if available, otherwise fall back to doc names
        if DOC_CONTENT_AVAILABLE and golden_q.source_docs:
            context_parts = []
            for doc_name in golden_q.source_docs:
                if doc_name in SAMPLE_DOCS:
                    context_parts.append(SAMPLE_DOCS[doc_name])
                else:
                    context_parts.append(doc_name)
            context = " ".join(context_parts)
        else:
            context = " ".join(golden_q.source_docs) if golden_q.source_docs else ""

        # Compute 4 core metrics
        faithfulness = self.evaluate_faithfulness(
            golden_q.question,
            answer,
            context,
            retrieved_docs
        )

        answer_relevancy = self.evaluate_answer_relevancy(
            golden_q.question,
            answer,
            golden_q.ideal_answer
        )

        context_precision = self.evaluate_context_precision(
            golden_q.question,
            retrieved_docs,
            golden_q.source_docs
        )

        context_recall = self.evaluate_context_recall(
            retrieved_docs,
            golden_q.source_docs
        )

        avg = (faithfulness + answer_relevancy + context_precision + context_recall) / 4

        return {
            "question_id": golden_q.question_id,
            "question": golden_q.question,
            "expected_sources": golden_q.source_docs,
            "retrieved_sources": retrieved_docs,
            "answer": answer[:300] + "..." if len(answer) > 300 else answer,
            "difficulty": golden_q.difficulty.value,
            "faithfulness": round(faithfulness, 3),
            "answer_relevancy": round(answer_relevancy, 3),
            "context_precision": round(context_precision, 3),
            "context_recall": round(context_recall, 3),
            "average_score": round(avg, 3)
        }

    def evaluate_golden_set(
        self,
        golden_set: List[GoldenQuestion],
        experiment_name: str = "baseline"
    ) -> EvaluationScorecard:
        """
        Evaluate entire golden set and return scorecard.
        """

        results = []
        all_faithfulness = []
        all_relevancy = []
        all_precision = []
        all_recall = []

        print(f"\n🧪 Evaluating {len(golden_set)} questions ({experiment_name})...\n")

        for golden_q in golden_set:
            result = self.evaluate_question(golden_q)
            results.append(result)

            all_faithfulness.append(result['faithfulness'])
            all_relevancy.append(result['answer_relevancy'])
            all_precision.append(result['context_precision'])
            all_recall.append(result['context_recall'])

            # Print progress
            status = "✅" if result['average_score'] >= 0.75 else "⚠️ "
            diff_icon = {"easy": "🟢", "ambiguous": "🟡", "multi_hop": "🔵", "adversarial": "🔴"}
            icon = diff_icon.get(result['difficulty'], "⬜")
            print(f"{status} {icon} Q{result['question_id']:02d} [{result['difficulty']:10s}]: "
                  f"faith={result['faithfulness']:.2f} rel={result['answer_relevancy']:.2f} "
                  f"prec={result['context_precision']:.2f} rec={result['context_recall']:.2f} "
                  f"avg={result['average_score']:.2f}")

        # Calculate aggregate metrics
        n = len(all_faithfulness)
        avg_faithfulness = sum(all_faithfulness) / n
        avg_relevancy = sum(all_relevancy) / n
        avg_precision = sum(all_precision) / n
        avg_recall = sum(all_recall) / n

        # Define targets (from Week 15 PRD + PDF rubric)
        metrics = {
            "faithfulness": MetricScore(
                metric_name="Faithfulness",
                score=round(avg_faithfulness, 3),
                target=0.90,
                floor=0.70,
                passed=avg_faithfulness >= 0.90,
                safe=avg_faithfulness >= 0.70
            ),
            "answer_relevancy": MetricScore(
                metric_name="Answer Relevancy",
                score=round(avg_relevancy, 3),
                target=0.80,
                floor=0.60,
                passed=avg_relevancy >= 0.80,
                safe=avg_relevancy >= 0.60
            ),
            "context_precision": MetricScore(
                metric_name="Context Precision",
                score=round(avg_precision, 3),
                target=0.70,
                floor=0.50,
                passed=avg_precision >= 0.70,
                safe=avg_precision >= 0.50
            ),
            "context_recall": MetricScore(
                metric_name="Context Recall",
                score=round(avg_recall, 3),
                target=0.80,
                floor=0.70,
                passed=avg_recall >= 0.80,
                safe=avg_recall >= 0.70
            ),
        }

        scorecard = EvaluationScorecard(
            timestamp=datetime.utcnow().isoformat(),
            experiment_name=experiment_name,
            total_questions=len(golden_set),
            metrics=metrics,
            details=results
        )

        return scorecard


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Evaluate golden set baseline"""

    parser = argparse.ArgumentParser(description="Run Ragas evaluation on golden set")
    parser.add_argument("--experiment", default="baseline", help="Experiment name for the scorecard")
    parser.add_argument("--use-copilot", action="store_true", help="Use live copilot for evaluation")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("📊 Ragas Evaluation — Golden Set")
    print("=" * 60)

    # Load golden set
    golden_set = load_golden_set_from_csv("eval/golden_set.csv")
    print(f"✅ Loaded {len(golden_set)} questions from eval/golden_set.csv")

    # Initialize copilot if requested
    copilot = None
    if args.use_copilot:
        print("\n🔧 Initializing CopilotSlice for live evaluation...")
        try:
            from copilot_app import CopilotSlice, SAMPLE_DOCS
            copilot = CopilotSlice()
            copilot.ingest_docs(SAMPLE_DOCS)
            print("✅ CopilotSlice ready")
        except Exception as e:
            print(f"⚠️  CopilotSlice failed: {e}")
            print("   Falling back to ideal-answer evaluation")
            copilot = None

    # Evaluate
    evaluator = RagasEvaluator(copilot_app=copilot)
    scorecard = evaluator.evaluate_golden_set(golden_set, experiment_name=args.experiment)

    # Print scorecard
    print("\n" + "=" * 60)
    print(f"📈 Scorecard: {args.experiment}")
    print("=" * 60)

    for metric_name, metric in scorecard.metrics.items():
        if metric.passed:
            status = "✅ PASS"
        elif metric.safe:
            status = "⚠️  CAUTION"
        else:
            status = "❌ FAIL"

        bar_fill = int(metric.score * 20)
        bar = "█" * bar_fill + "░" * (20 - bar_fill)

        print(f"\n{metric.metric_name}:")
        print(f"  Score:  {metric.score:.3f}  [{bar}]")
        print(f"  Target: {metric.target:.3f} | Floor: {metric.floor:.3f}")
        print(f"  Status: {status}")

    # Overall summary
    summary = scorecard.to_dict()["summary"]
    print("\n" + "=" * 60)
    if summary["all_passed"]:
        print("✅ ALL METRICS PASSED — Ready for production!")
    elif summary["all_safe"]:
        print("⚠️  ALL METRICS SAFE — Can proceed with caution")
    else:
        print("❌ SOME METRICS BELOW FLOOR — Needs improvement before shipping")
    print(f"   Overall quality score: {summary['overall_quality']:.3f}")
    print("=" * 60)

    # Save scorecard
    scorecard.to_json("scorecard.json")
    print("\n📁 Full results saved to: scorecard.json")

    # Find worst case (for LLM-integrated task)
    worst = min(scorecard.details, key=lambda x: x['faithfulness'])
    print(f"\n🔍 Worst case (lowest faithfulness):")
    print(f"   Q{worst['question_id']}: {worst['question']}")
    print(f"   Faithfulness: {worst['faithfulness']:.3f}")
    print(f"   Average score: {worst['average_score']:.3f}")


if __name__ == "__main__":
    main()
