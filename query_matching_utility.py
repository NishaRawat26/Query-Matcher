import asyncio
from pydantic import BaseModel, Field
from config import llm_async_conn
import json, re
from rapidfuzz import fuzz
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Union

# ---------- LLM structured ouptut schema --------
class ScoreItem(BaseModel):
    search_column_value: str = Field(..., description="column value to be scored")
    score: float = Field(..., ge=0, le=1)

class LLMResponse(BaseModel):
    scores: List[ScoreItem]

# ----------main -------

class QueryMatcher:

    def __init__(self, tool_extracted_param: str, search_column: str, return_columns: Optional[List[str]] = None):
        """
        Input:
            tool_extracted_param (str): Tool Params extracted from user query.
            search_column (str): Column to match against.
            return_columns (Optional[List[str]]): Columns to return (default: all).
            top_n (int): Number of top matches.
            threshold (float): Minimum score (0-1) for relavent result.
        """
        self.tool_extracted_param = tool_extracted_param
        self.search_column = search_column
        self.return_columns = return_columns
        self.top_n = 10
        self.threshold = 0.5
        self.max_retries = 3

    def fuzzy_search(self, df_table: pd.DataFrame) -> List[Dict]:
        """
            Perform fuzzy matching between a user query and a DataFrame column.
            Input:
                df (pd.DataFrame): Input dataset (DB Table).
            Returns:
                List[Dict]: List of matched results with "score" and selected columns.
        """
        try:
            # Validate column
            if self.search_column not in df_table.columns:
                raise ValueError(f"{self.search_column} not found in dataframe")

            # Default: return all columns
            final_return_columns =  self.return_columns or list(df_table.columns)

            # Normalize input and column values
            user_query = self.tool_extracted_param.lower()
            search_values = df_table[self.search_column].astype(str).str.lower().tolist()
            scores = []
            # print("\ndb search column values---->",search_values)

            for desc in search_values:
                score_candidates = [
                    fuzz.token_set_ratio(user_query, desc),
                    fuzz.token_sort_ratio(user_query, desc),
                    fuzz.partial_ratio(user_query, desc)
                ]
                final_score = max(score_candidates) / 100
                scores.append(final_score)

            scores = np.array(scores)

            # Get top N indices
            sorted_indices = np.argsort(scores)[::-1][:self.top_n]

            # Apply threshold filter
            final_indices = [i for i in sorted_indices if scores[i] >= self.threshold]

            if not final_indices:
                return []

            # Build results
            results: List[Dict] = []
            for idx in final_indices:
                row = df_table.iloc[idx]

                result: Dict = {"score": float(scores[idx])}

                for col in final_return_columns:
                    result[col] = row[col]

                results.append(result)
            
            # Sort final output
            return sorted(results, key=lambda x: x["score"], reverse=True)
        
        except Exception as error:
            print("Error in fuzzy_search: ",error)
            raise

    def should_use_llm(self, fuzzy_search_result : List[Dict]) -> bool:
        if not isinstance(fuzzy_search_result, list) or len(fuzzy_search_result) <= 1:
            return False

        top1 = fuzzy_search_result[0]["score"]
        top2 = fuzzy_search_result[1]["score"] if len(fuzzy_search_result) > 1 else 0

        if top1 >= 0.80 and (top1 - top2) >= 0.12:
            return False

        return True
    
    async def select_best_match_llm(self, fuzzy_search_result: List[Dict]) -> Union[Dict, List[Dict], None]:
        """
        Rerank fuzzy search results using LLM.

        Input:
            fuzzy_search_result (List[Dict]): List of fuzzy matched results (with score)
        Returns:
            Best match (dict), multiple matches (list), or None
        """
        if not fuzzy_search_result:
            return None

        if len(fuzzy_search_result) == 1:
             return fuzzy_search_result[0], None

        if self.search_column not in fuzzy_search_result[0]:
            raise ValueError(f"{self.search_column} not found in fuzzy result")

        database_values = []
        for item in fuzzy_search_result:
            context = item.get(self.search_column)
            database_values.append({
                "search_column_value": context,
                "system_score": round(item.get("score", 0), 3)
            })
        # print("\nllm search context --->",database_values)
        prompt = f""" User query:
            {self.tool_extracted_param}

            Possible values from database:
            {database_values}

            Assign a confidence score (0 to 1) for how well each value matches the query while considering the semantic meaning.

            Database Values includes the following things:
            - System score = initial relevance signal
            - search column value = The parametrs that need to me match against the query and assign confidence score between 0-1

            Critical Matching Rules:
            - Identify ALL key concepts in the query (equipment, component, attribute)
            - A valid match MUST cover ALL important concepts from the query
            - If any important concept is missing or not matching in the option, penalize the score heavily

            Strict Rules:
            - Avoid guessing. Always interpret the user query based on its semantic meaning and leverage contextual information from the database search column values before selecting a result.
            - Prefer EXACT match when available
            - If one option clearly matches better, give it significantly higher score

            Examples of strict matching:
            - pressure ≠ flow ≠ temperature
            - compressor ≠ reactor ≠ furnance ≠ column
            - A ≠ B if suffix differs (e.g., "RADIAL A" vs "RADIAL B")

            Rules:
            - Only use values from the provided list
            - Do NOT invent new values
            - If NONE of the options match the query, assign low scores
            - It is possible that no option is correct
            
            Return structured output.
        """
        try:
            # ---- Structured LLM ----
            llm = llm_async_conn.with_structured_output(LLMResponse)
            llm_response = None
            # ---- LLM call with retry----  
            for attempt in range(self.max_retries):
                try:
                    llm_response : LLMResponse = await llm.ainvoke([
                        {"role": "system", "content": "You are a strict query matching engine."},
                        {"role": "user", "content": prompt}
                    ])
                    break
                except Exception as error:
                    print(f"LLM attempt {attempt+1} failed:", error)

                    if attempt == self.max_retries - 1:
                        raise

                    # increasing wait time between retries (exponential backoff)
                    await asyncio.sleep(0.5 * (2 ** attempt))
            
            if not llm_response or not llm_response.scores:
                return None, None
            # print("\nllm_response----->",llm_response)

            # Sort scores descending
            sorted_scores = sorted(llm_response.scores, key=lambda x: x.score, reverse=True)
            # best_value = sorted_scores[0].search_column_value
            best_score = sorted_scores[0].score

            # ---------- Reject if score below this threshold ----------
            if best_score < 0.65:
                return None, llm_response

            ## Find values with similar confidence
            # similar_values = [row.search_column_value  for row in sorted_scores if abs(row.score - best_score) <= max(0.05, best_score * 0.1)]

            similar_values = [row.search_column_value for row in sorted_scores if row.score >= best_score - 0.05]

            # Map back to full dictionaries
            matched = [item for item in fuzzy_search_result if item.get(self.search_column) in similar_values]
            if len(matched) > 1:
                return matched,  llm_response 
            return matched[0], llm_response

            # ---------- step 4: LLM vs FUZZY ----------
            # if best_score > 0.75 and (best_score - fuzzy_top["score"]) > 0.25:
            #     print("best_score - fuzzy_top['score']------------->",best_score - fuzzy_top["score"])
            #     for item in fuzzy_search_result:
            #         if item.get(self.search_column) == best_value:
            #             return item

        except Exception as error:
            print("Error in select_best_match_llm: ",error)
            return (fuzzy_search_result[0] if fuzzy_search_result else None), None
            
    async def resolve_query(self, df_table: pd.DataFrame) -> Union[Dict, List[Dict], None]:
        try:
            fuzzy_search_result = self.fuzzy_search(df_table)
            # print("\nfuzzy_search_result---->", fuzzy_search_result)

            if not fuzzy_search_result:
                return None, None, None
        
            if not self.should_use_llm(fuzzy_search_result):
                top_score = fuzzy_search_result[0]["score"]
                # print("\nnot use llm top score --->", top_score)
                if top_score >= 0.7:   # safe threshold
                    return fuzzy_search_result[0], None, fuzzy_search_result
                else:
                    return None, None, fuzzy_search_result
            final_result, llm_response = await self.select_best_match_llm(fuzzy_search_result)
            return final_result, llm_response, fuzzy_search_result
        except Exception as error:
            print("error in resolve_query: ",error)
            raise
        
