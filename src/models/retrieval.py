"""
Hybrid RAG + Graph-RAG Solution Finder
Combines semantic search with keyword matching, metadata filtering, and graph-based relationships.
Uses categorization output to improve retrieval and maps relationships between entities.
"""

# # Disable TensorFlow to avoid Keras 3 compatibility issues
import os
os.environ['USE_TF'] = '0'
os.environ['TRANSFORMERS_NO_TF'] = '1'

import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, asdict
from collections import defaultdict
import logging
import re

# Embeddings and vector search
from sentence_transformers import SentenceTransformer
import faiss

# Graph structure
import networkx as nx

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Container for search results"""
    ticket_id: str
    similarity_score: float
    keyword_score: float
    category_match_score: float
    resolution_success_score: float
    combined_score: float
    category: str
    subcategory: str
    resolution: str
    resolution_helpful: bool
    resolution_time_hours: float
    product: str
    error_codes: List[str]
    tags: List[str]
    related_tickets: List[str]


@dataclass
class KnowledgeGraph:
    """Container for the knowledge graph structure"""
    graph: nx.MultiDiGraph
    product_nodes: Set[str]
    issue_nodes: Set[str]
    solution_nodes: Set[str]
    entity_nodes: Set[str]


class HybridRAGRetriever:
    """
    Hybrid retrieval system combining:
    - Semantic search using embeddings
    - Keyword matching (TF-IDF)
    - Metadata filtering (category, product, etc.)
    - Graph-based entity relationships
    - Re-ranking based on resolution success and relevance
    """

    def __init__(self, data_dir: str = "data",
                 embedding_model: str = "all-MiniLM-L6-v2",
                 use_categorizer: bool = True):
        self.data_dir = Path(data_dir)
        self.processed_dir = self.data_dir / "processed"
        self.models_dir = self.data_dir / "models"
        self.retrieval_dir = self.models_dir / "retrieval"
        self.retrieval_dir.mkdir(exist_ok=True, parents=True)

        # Embedding model for semantic search
        logger.info(f"Loading embedding model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()

        # Vector index
        self.vector_index = None
        self.ticket_embeddings = None

        # Knowledge base
        self.tickets_df = None
        self.ticket_index = {}  # ticket_id -> index mapping

        # Knowledge graph
        self.knowledge_graph = None

        # Entity extraction patterns
        self.error_code_pattern = re.compile(r'ERROR_\w+_\d+|[A-Z]+_\d+|ERR\d+')
        self.product_pattern = re.compile(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:Pro|Enterprise|Lite|Plus)\b')

        # Categorizer integration
        self.use_categorizer = use_categorizer
        self.category_encoder = None
        self.subcategory_encoder = None

        # Resolution success cache
        self.resolution_success_rates = {}

    def load_ticket_data(self) -> pd.DataFrame:
        """Load processed ticket data"""
        logger.info("Loading ticket data for retrieval system")

        # Load all splits for complete knowledge base
        train_df = pd.read_parquet(self.processed_dir / "train.parquet")
        val_df = pd.read_parquet(self.processed_dir / "validation.parquet")
        test_df = pd.read_parquet(self.processed_dir / "test.parquet")

        # Combine all data for knowledge base
        self.tickets_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

        # Create ticket index mapping
        self.ticket_index = {
            ticket_id: idx
            for idx, ticket_id in enumerate(self.tickets_df['ticket_id'])
        }

        logger.info(f"Loaded {len(self.tickets_df)} tickets into knowledge base")
        return self.tickets_df

    def load_categorizer_components(self):
        """Load categorizer encoders for category-aware retrieval"""
        if not self.use_categorizer:
            return

        try:
            with open(self.models_dir / 'category_encoder.pkl', 'rb') as f:
                self.category_encoder = pickle.load(f)

            with open(self.models_dir / 'subcategory_encoder.pkl', 'rb') as f:
                self.subcategory_encoder = pickle.load(f)

            logger.info("Loaded categorizer components successfully")
        except FileNotFoundError:
            logger.warning("Categorizer components not found. Run categorizer first.")
            self.use_categorizer = False

    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Extract entities from text (error codes, product names, technical terms)"""
        entities = {
            'error_codes': [],
            'products': [],
            'technical_terms': []
        }

        if not isinstance(text, str):
            return entities

        # Extract error codes
        error_codes = self.error_code_pattern.findall(text)
        entities['error_codes'] = list(set(error_codes))

        # Extract product names (basic pattern matching)
        products = self.product_pattern.findall(text)
        entities['products'] = list(set(products))

        # Extract technical terms (capitalized words/phrases)
        tech_terms = re.findall(r'\b[A-Z][a-z]*(?:[A-Z][a-z]*)+\b', text)
        entities['technical_terms'] = list(set(tech_terms))[:10]  # Limit

        return entities

    def build_knowledge_graph(self) -> KnowledgeGraph:
        """
        Build knowledge graph mapping:
        - Products - Issues - Solutions - Historical - Tickets
        - Entity relationships (error codes, technical terms)
        """
        logger.info("Building knowledge graph...")

        G = nx.MultiDiGraph()

        product_nodes = set()
        issue_nodes = set()
        solution_nodes = set()
        entity_nodes = set()

        for idx, ticket in self.tickets_df.iterrows():
            ticket_id = ticket['ticket_id']

            # Add ticket node
            G.add_node(
                ticket_id,
                node_type='ticket',
                category=str(ticket['category']),
                subcategory=str(ticket['subcategory']),
                resolution_helpful=ticket.get('resolution_helpful', False),
                resolution_time=ticket.get('resolution_time_hours', 0)
            )

            # Product node
            product = str(ticket['product'])
            product_key = f"PRODUCT:{product}"
            product_nodes.add(product_key)
            G.add_node(product_key, node_type='product', name=product)
            G.add_edge(ticket_id, product_key, relation='uses_product')

            # Category/Issue node
            category = str(ticket['category'])
            subcategory = str(ticket['subcategory'])
            issue_key = f"ISSUE:{category}:{subcategory}"
            issue_nodes.add(issue_key)
            G.add_node(issue_key, node_type='issue', category=category, subcategory=subcategory)
            G.add_edge(ticket_id, issue_key, relation='has_issue')

            # Solution/Resolution code node
            resolution_code = str(ticket.get('resolution_code', 'UNKNOWN'))
            solution_key = f"SOLUTION:{resolution_code}"
            solution_nodes.add(solution_key)
            G.add_node(
                solution_key,
                node_type='solution',
                resolution_code=resolution_code,
                avg_success_rate=0.0  # Will be computed later
            )
            G.add_edge(issue_key, solution_key, relation='resolved_by')
            G.add_edge(ticket_id, solution_key, relation='used_solution')

            # Extract and link entities
            combined_text = f"{ticket.get('subject', '')} {ticket.get('description', '')} {ticket.get('error_logs', '')}"
            entities = self.extract_entities(combined_text)

            # Error code entities
            for error_code in entities['error_codes']:
                entity_key = f"ERROR:{error_code}"
                entity_nodes.add(entity_key)
                G.add_node(entity_key, node_type='error_code', code=error_code)
                G.add_edge(ticket_id, entity_key, relation='has_error')
                G.add_edge(entity_key, issue_key, relation='causes')

            # Product entities from text
            for product_entity in entities['products']:
                entity_key = f"PRODUCT_ENTITY:{product_entity}"
                entity_nodes.add(entity_key)
                G.add_node(entity_key, node_type='product_entity', name=product_entity)
                G.add_edge(ticket_id, entity_key, relation='mentions')

            # Related tickets
            related = ticket.get('related_tickets', [])
            if isinstance(related, list):
                for related_id in related:
                    if related_id in self.ticket_index:
                        G.add_edge(ticket_id, related_id, relation='related_to')

        # Compute solution success rates
        self._compute_solution_success_rates(G, solution_nodes)

        kg = KnowledgeGraph(
            graph=G,
            product_nodes=product_nodes,
            issue_nodes=issue_nodes,
            solution_nodes=solution_nodes,
            entity_nodes=entity_nodes
        )

        logger.info(f"Knowledge graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
        logger.info(f"  Products: {len(product_nodes)}, Issues: {len(issue_nodes)}, "
                   f"Solutions: {len(solution_nodes)}, Entities: {len(entity_nodes)}")

        self.knowledge_graph = kg
        return kg

    def _compute_solution_success_rates(self, G: nx.MultiDiGraph, solution_nodes: Set[str]):
        """Compute success rates for each solution based on resolution_helpful"""
        for solution_node in solution_nodes:
            # Find all tickets that used this solution
            ticket_edges = [
                (u, v) for u, v, data in G.in_edges(solution_node, data=True)
                if data.get('relation') == 'used_solution'
            ]

            if not ticket_edges:
                continue

            helpful_count = 0
            total_count = 0

            for ticket_id, _ in ticket_edges:
                if ticket_id in G.nodes:
                    ticket_data = G.nodes[ticket_id]
                    if 'resolution_helpful' in ticket_data:
                        total_count += 1
                        if ticket_data['resolution_helpful']:
                            helpful_count += 1

            success_rate = helpful_count / total_count if total_count > 0 else 0.0
            G.nodes[solution_node]['avg_success_rate'] = success_rate

            # Cache for quick lookup
            self.resolution_success_rates[solution_node] = success_rate

    def build_vector_index(self) -> faiss.IndexFlatL2:
        """Build FAISS vector index for semantic search"""
        logger.info("Building vector index for semantic search...")

        # Prepare text for embedding
        texts = []
        for idx, ticket in self.tickets_df.iterrows():
            # Combine relevant fields
            text = f"{ticket.get('subject', '')} {ticket.get('description', '')} " \
                   f"{ticket.get('category', '')} {ticket.get('subcategory', '')} " \
                   f"{ticket.get('product', '')} {ticket.get('resolution', '')}"
            texts.append(text)

        # Generate embeddings
        logger.info(f"Generating embeddings for {len(texts)} tickets...")
        embeddings = self.embedding_model.encode(
            texts,
            show_progress_bar=True,
            batch_size=32,
            normalize_embeddings=True
        )

        self.ticket_embeddings = embeddings

        # Build FAISS index
        dimension = embeddings.shape[1]
        self.vector_index = faiss.IndexFlatL2(dimension)
        self.vector_index.add(embeddings.astype('float32'))

        logger.info(f"Vector index built with {self.vector_index.ntotal} vectors")
        return self.vector_index

    def semantic_search(self, query: str, top_k: int = 50) -> List[Tuple[int, float]]:
        """Perform semantic search using embeddings"""
        # Encode query
        query_embedding = self.embedding_model.encode([query], normalize_embeddings=True)

        # Search in FAISS index
        distances, indices = self.vector_index.search(
            query_embedding.astype('float32'),
            top_k
        )

        # Convert L2 distance to similarity score (inverse)
        similarities = 1 / (1 + distances[0])

        return list(zip(indices[0], similarities))

    def keyword_search(self, query: str, tickets_df: pd.DataFrame) -> Dict[int, float]:
        """Perform keyword matching using TF-IDF-like scoring"""
        query_tokens = set(query.lower().split())

        keyword_scores = {}

        for idx, ticket in tickets_df.iterrows():
            text = f"{ticket.get('subject', '')} {ticket.get('description', '')} " \
                   f"{ticket.get('error_logs', '')} {ticket.get('tags', '')}"
            text_lower = text.lower()

            # Count keyword matches
            matches = sum(1 for token in query_tokens if token in text_lower)
            score = matches / len(query_tokens) if query_tokens else 0.0

            keyword_scores[idx] = score

        return keyword_scores

    def metadata_filter(self, category: Optional[str] = None,
                       subcategory: Optional[str] = None,
                       product: Optional[str] = None) -> pd.DataFrame:
        """Filter tickets by metadata"""
        filtered_df = self.tickets_df.copy()

        if category:
            filtered_df = filtered_df[filtered_df['category'] == category]

        if subcategory:
            filtered_df = filtered_df[filtered_df['subcategory'] == subcategory]

        if product:
            filtered_df = filtered_df[filtered_df['product'] == product]

        return filtered_df

    def graph_expansion(self, ticket_ids: List[str], max_hops: int = 2) -> Set[str]:
        """Expand search results using graph relationships"""
        if not self.knowledge_graph:
            return set(ticket_ids)

        G = self.knowledge_graph.graph
        expanded = set(ticket_ids)

        for ticket_id in ticket_ids:
            if ticket_id not in G:
                continue

            # Get neighbors within max_hops
            for node in nx.single_source_shortest_path_length(
                G, ticket_id, cutoff=max_hops
            ).keys():
                if G.nodes.get(node, {}).get('node_type') == 'ticket':
                    expanded.add(node)

        return expanded

    def compute_category_match_score(self, ticket_category: str,
                                     ticket_subcategory: str,
                                     predicted_category: Optional[str] = None,
                                     predicted_subcategory: Optional[str] = None) -> float:
        """Compute category match score"""
        score = 0.0

        if predicted_category and str(ticket_category) == str(predicted_category):
            score += 0.5

        if predicted_subcategory and str(ticket_subcategory) == str(predicted_subcategory):
            score += 0.5

        return score

    def compute_resolution_success_score(self, ticket_id: str) -> float:
        """Get resolution success score for a ticket"""
        if not self.knowledge_graph:
            # Fallback to simple resolution_helpful
            ticket_data = self.tickets_df[
                self.tickets_df['ticket_id'] == ticket_id
            ]
            if not ticket_data.empty:
                return 1.0 if ticket_data.iloc[0].get('resolution_helpful', False) else 0.3
            return 0.5

        # Use graph-based solution success rate
        G = self.knowledge_graph.graph

        if ticket_id not in G:
            return 0.5

        # Get solution nodes connected to this ticket
        solution_edges = [
            v for u, v, data in G.out_edges(ticket_id, data=True)
            if data.get('relation') == 'used_solution'
        ]

        if solution_edges:
            # Average success rate of solutions
            success_scores = [
                self.resolution_success_rates.get(sol, 0.5)
                for sol in solution_edges
            ]
            return np.mean(success_scores) if success_scores else 0.5

        return 0.5

    def re_rank_results(self,
                       semantic_results: List[Tuple[int, float]],
                       keyword_scores: Dict[int, float],
                       predicted_category: Optional[str] = None,
                       predicted_subcategory: Optional[str] = None,
                       weights: Dict[str, float] = None) -> List[SearchResult]:
        """
        Re-rank results based on multiple signals:
        - Semantic similarity
        - Keyword matching
        - Category relevance
        - Resolution success rate
        """
        if weights is None:
            weights = {
                'semantic': 0.35,
                'keyword': 0.20,
                'category': 0.25,
                'resolution_success': 0.20
            }

        results = []

        for idx, semantic_score in semantic_results:
            ticket = self.tickets_df.iloc[idx]
            ticket_id = ticket['ticket_id']

            # Get individual scores
            keyword_score = keyword_scores.get(idx, 0.0)

            category_score = self.compute_category_match_score(
                ticket['category'],
                ticket['subcategory'],
                predicted_category,
                predicted_subcategory
            )

            resolution_score = self.compute_resolution_success_score(ticket_id)

            # Compute combined score
            combined_score = (
                weights['semantic'] * semantic_score +
                weights['keyword'] * keyword_score +
                weights['category'] * category_score +
                weights['resolution_success'] * resolution_score
            )

            # Extract entities
            entities = self.extract_entities(
                f"{ticket.get('subject', '')} {ticket.get('description', '')} "
                f"{ticket.get('error_logs', '')}"
            )

            result = SearchResult(
                ticket_id=ticket_id,
                similarity_score=float(semantic_score),
                keyword_score=float(keyword_score),
                category_match_score=float(category_score),
                resolution_success_score=float(resolution_score),
                combined_score=float(combined_score),
                category=str(ticket['category']),
                subcategory=str(ticket['subcategory']),
                resolution=str(ticket.get('resolution', '')),
                resolution_helpful=bool(ticket.get('resolution_helpful', False)),
                resolution_time_hours=float(ticket.get('resolution_time_hours', 0)),
                product=str(ticket['product']),
                error_codes=entities['error_codes'],
                tags=ticket.get('tags', []) if isinstance(ticket.get('tags'), list) else [],
                related_tickets=ticket.get('related_tickets', []) if isinstance(ticket.get('related_tickets'), list) else []
            )

            results.append(result)

        # Sort by combined score
        results.sort(key=lambda x: x.combined_score, reverse=True)

        return results

    def search(self,
               query: str,
               predicted_category: Optional[str] = None,
               predicted_subcategory: Optional[str] = None,
               product_filter: Optional[str] = None,
               top_k: int = 10,
               use_graph_expansion: bool = True) -> List[SearchResult]:
        """
        Main search method combining all retrieval strategies

        Args:
            query: Search query text
            predicted_category: Predicted category from categorizer
            predicted_subcategory: Predicted subcategory from categorizer
            product_filter: Optional product filter
            top_k: Number of results to return
            use_graph_expansion: Whether to expand results using graph

        Returns:
            List of SearchResult objects ranked by relevance
        """
        logger.info(f"Searching for: '{query[:100]}...'")

        # Apply metadata filtering
        search_df = self.tickets_df
        if product_filter:
            search_df = self.metadata_filter(product=product_filter)
            logger.info(f"Filtered to {len(search_df)} tickets for product: {product_filter}")

        # Semantic search (retrieve more candidates for re-ranking)
        semantic_results = self.semantic_search(query, top_k=min(100, len(search_df)))

        # Keyword search
        keyword_scores = self.keyword_search(query, search_df)

        # Re-rank results
        ranked_results = self.re_rank_results(
            semantic_results,
            keyword_scores,
            predicted_category,
            predicted_subcategory
        )

        # Graph expansion (optional)
        if use_graph_expansion and self.knowledge_graph:
            top_ticket_ids = [r.ticket_id for r in ranked_results[:top_k]]
            expanded_ids = self.graph_expansion(top_ticket_ids, max_hops=1)

            # Add expanded results if not already in top results
            current_ids = set(top_ticket_ids)
            for ticket_id in expanded_ids:
                if ticket_id not in current_ids and len(current_ids) < top_k * 2:
                    # Add with lower score
                    ticket_data = self.tickets_df[
                        self.tickets_df['ticket_id'] == ticket_id
                    ]
                    if not ticket_data.empty:
                        ticket = ticket_data.iloc[0]
                        entities = self.extract_entities(
                            f"{ticket.get('subject', '')} {ticket.get('description', '')}"
                        )

                        result = SearchResult(
                            ticket_id=ticket_id,
                            similarity_score=0.0,
                            keyword_score=0.0,
                            category_match_score=0.5,
                            resolution_success_score=self.compute_resolution_success_score(ticket_id),
                            combined_score=0.3,  # Lower score for graph-expanded
                            category=str(ticket['category']),
                            subcategory=str(ticket['subcategory']),
                            resolution=str(ticket.get('resolution', '')),
                            resolution_helpful=bool(ticket.get('resolution_helpful', False)),
                            resolution_time_hours=float(ticket.get('resolution_time_hours', 0)),
                            product=str(ticket['product']),
                            error_codes=entities['error_codes'],
                            tags=ticket.get('tags', []),
                            related_tickets=ticket.get('related_tickets', [])
                        )
                        ranked_results.append(result)
                        current_ids.add(ticket_id)

            # Re-sort after expansion
            ranked_results.sort(key=lambda x: x.combined_score, reverse=True)

        # Return top-k results
        final_results = ranked_results[:top_k]

        logger.info(f"Returned {len(final_results)} results")
        return final_results

    def build_retrieval_system(self):
        """Build complete retrieval system: load data, build index, build graph"""
        logger.info("Building hybrid RAG retrieval system...")

        # Load data
        self.load_ticket_data()

        # Load categorizer components
        self.load_categorizer_components()

        # Build vector index
        self.build_vector_index()

        # Build knowledge graph
        self.build_knowledge_graph()

        logger.info("Retrieval system built successfully!")

    def save_retrieval_system(self):
        """Save retrieval system components"""
        logger.info("Saving retrieval system...")

        # Save vector index
        faiss.write_index(self.vector_index, str(self.retrieval_dir / "vector_index.faiss"))

        # Save embeddings
        np.save(self.retrieval_dir / "ticket_embeddings.npy", self.ticket_embeddings)

        # Save knowledge graph
        nx.write_gpickle(self.knowledge_graph.graph, self.retrieval_dir / "knowledge_graph.gpickle")

        # Save metadata
        metadata = {
            'num_tickets': len(self.tickets_df),
            'embedding_dim': self.embedding_dim,
            'num_graph_nodes': self.knowledge_graph.graph.number_of_nodes(),
            'num_graph_edges': self.knowledge_graph.graph.number_of_edges(),
            'resolution_success_rates': self.resolution_success_rates
        }

        with open(self.retrieval_dir / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info("Retrieval system saved successfully!")

    def load_retrieval_system(self):
        """Load pre-built retrieval system"""
        logger.info("Loading retrieval system...")

        # Load data
        self.load_ticket_data()

        # Load categorizer components
        self.load_categorizer_components()

        # Load vector index
        self.vector_index = faiss.read_index(str(self.retrieval_dir / "vector_index.faiss"))

        # Load embeddings
        self.ticket_embeddings = np.load(self.retrieval_dir / "ticket_embeddings.npy")

        # Load knowledge graph
        graph = nx.read_gpickle(self.retrieval_dir / "knowledge_graph.gpickle")

        # Reconstruct knowledge graph object
        product_nodes = {n for n, d in graph.nodes(data=True) if d.get('node_type') == 'product'}
        issue_nodes = {n for n, d in graph.nodes(data=True) if d.get('node_type') == 'issue'}
        solution_nodes = {n for n, d in graph.nodes(data=True) if d.get('node_type') == 'solution'}
        entity_nodes = {n for n, d in graph.nodes(data=True) if d.get('node_type') in ['error_code', 'product_entity']}

        self.knowledge_graph = KnowledgeGraph(
            graph=graph,
            product_nodes=product_nodes,
            issue_nodes=issue_nodes,
            solution_nodes=solution_nodes,
            entity_nodes=entity_nodes
        )

        # Load metadata
        with open(self.retrieval_dir / "metadata.json", 'r') as f:
            metadata = json.load(f)
            self.resolution_success_rates = metadata['resolution_success_rates']

        logger.info("Retrieval system loaded successfully!")


def main():
    """Main execution function"""
    retriever = HybridRAGRetriever(data_dir="data")

    # Build retrieval system
    retriever.build_retrieval_system()

    # Save retrieval system
    retriever.save_retrieval_system()

    # Example search
    query = "Database sync failing with timeout error after update"
    results = retriever.search(
        query=query,
        predicted_category="Technical Issue",
        predicted_subcategory="Configuration",
        top_k=5
    )

    print("\n" + "="*80)
    print(f"SEARCH RESULTS for: '{query}'")
    print("="*80)

    for i, result in enumerate(results, 1):
        print(f"\n{i}. Ticket: {result.ticket_id}")
        print(f"   Category: {result.category} > {result.subcategory}")
        print(f"   Product: {result.product}")
        print(f"   Combined Score: {result.combined_score:.4f}")
        print(f"     - Semantic: {result.similarity_score:.4f}")
        print(f"     - Keyword: {result.keyword_score:.4f}")
        print(f"     - Category Match: {result.category_match_score:.4f}")
        print(f"     - Resolution Success: {result.resolution_success_score:.4f}")
        print(f"   Resolution Helpful: {result.resolution_helpful}")
        print(f"   Error Codes: {result.error_codes}")
        print(f"   Resolution: {result.resolution[:150]}...")

    print("\n" + "="*80)
    print("Retrieval system ready!")


if __name__ == "__main__":
    main()