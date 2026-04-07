# Query Matching Utility (Fuzzy Search + LLM Reranking)

# Installation & Setup

## 1. Install uv (Python package manager)

```bash
pip install uv
```
## 2. Install Python (via uv)
```bash
uv python install 3.13
```
## 3. Create Virtual Environment
```bash
uv venv
```
## 4. Activate Virtual Environment
```bash
.venv\Scripts\activate
```
## 5. Install Dependencies
All required packages are listed in requirements.txt.
```bash
uv pip install -r requirements.txt

```

# Overall Flow

This utility provides an end-to-end pipeline to match tool extracted parameter against a dataset column using:

- **Fuzzy Matching (RapidFuzz)** → Retrieve top N candidate matches from a dataset
- **LLM Reranking (Structured Output + Retry)** → Select the best match using semantic understanding 


```python
Tool extracted parameter + db table
   ↓
Fuzzy Search → Top-N candidates
   ↓
should_use_llm → decision
   ↓
LLM Reranking → only if needed
   ↓
Final Result
```
---

# Main Design

All functionality is encapsulated inside a single class:

```python
QueryMatcher
```
This class handles:

- Fuzzy search (retrieval)
- Decision logic (whether LLM is needed)
- LLM reranking (semantic refinement)
- Final result resolution

## Class Initialization
QueryMatcher(
    tool_extracted_param: str, 
    search_column: str, 
    return_columns: Optional[List[str]] = None
)

### Parameters

| Parameter            | Type      | Description                      |
| -------------------- | --------- | -------------------------------- |
| tool_extracted_param | str       | tool extracted parameter         |
| search_column        | str       | Column to match against          |
| return_columns       | List[str] | Columns to return (default: all) |

### Internal Default Parameters

| Attribute   | Value |
| ----------- | ----- |
| top_n       | 10    |
| threshold   | 0.5   |
| max_retries | 3     |

---

## Main Entry Point

Executes the full pipeline:

- Runs fuzzy search (Top-N candidates)
- Decides if LLM is needed
- Applies LLM reranking (if required)
- Returns final best match / multiple matches / None

### Function
```python
async resolve_query(self, df_table: pd.DataFrame)
```

### Example Usage
```python 
df = pd.DataFrame([
    {"description": "COMP IMPELLER END RADIAL A", "alias": "35_VI_C7302A"},
    {"description": "COMP IMPELLER END RADIAL B", "alias": "35_VI_C7302B"}
])

matcher = QueryMatcher(
    tool_extracted_param="comp imp end radial a",
    search_column="description",
    return_columns=["description", "alias"]
)

result, _, _ = await matcher.resolve_query(df)
```

### Example Output (Single Best Match)

```python
{
  "alias": "35_VI_C7302A",
  "description": "COMP IMPELLER END RADIAL A",
  "score": 0.92
}
```

### Example Output (Ambiguous)

```python
[
  {
    "alias": "35_VI_C7302A",
    "description": "COMP IMPELLER END RADIAL A",
    "score": 0.92
  },
  {
    "alias": "35_VI_C7302B",
    "description": "COMP IMPELLER END RADIAL B",
    "score": 0.90
  }
]
```
---

# Method Description
## 1. Fuzzy Search

### Function

```python
fuzzy_search(self, df_table: pd.DataFrame) -> List[Dict]
```

### Inputs

| Parameter              | Type      | Description                            |
| ---------------------- | --------- | -------------------------------------- |
| df                     | DataFrame | Input dataset (db table)               |

### Description
- Uses RapidFuzz scoring:
  - token_set_ratio
  - token_sort_ratio
  - partial_ratio
- Final score = max of all three / 100
- Returns Top-N results (default = 10)
- Applies threshold filtering (default = 0.5)

### Example Input

```python
import pandas as pd

data = pd.DataFrame([
    {"description": "COMP IMPELLER END RADIAL A", "alias": "35_VI_C7302A"},
    {"description": "COMP IMPELLER END RADIAL B", "alias": "35_VI_C7302B"}
])

matcher = QueryMatcher("comp imp end radial a", "description", ["description", "alias"])

results = matcher.fuzzy_search(data)
```
### Example Output

```python
[
  {
    "score": 0.92,
    "description": "COMP IMPELLER END RADIAL A",
    "alias": "35_VI_C7302A"
  },
  {
    "score": 0.90,
    "description": "COMP IMPELLER END RADIAL B",
    "alias": "35_VI_C7302B"
  }
]
```
---

## 2. LLM Usage Decision (should_use_llm)

Before calling the LLM, we apply a decision rule to avoid unnecessary LLM calls and reduce latency.

### Function

```python
def should_use_llm(self, fuzzy_search_result: List[Dict]) -> bool:
```
### Inputs

| Parameter            | Type       | Description                                          |
| -------------------- | ---------- | ---------------------------------------------------- |
| fuzzy_search_result  | List[Dict] | Output from `fuzzy_search`                           |


### Example Input & Output (`should_use_llm`)

#### Case 1: High Confidence → Skip LLM

```python
fuzzy_search_result = [
    {"score": 0.91, "description": "COMP IMPELLER END RADIAL A"},
    {"score": 0.70, "description": "COMP internal Pressure"}
]
matcher = QueryMatcher("comp imp end radial a", "description", ["description", "alias"])
matcher.should_use_llm(fuzzy_search_result)
```
#### Output
```python
False
```

#### Case 2: Close Scores → Use LLM

```python
fuzzy_search_result = [
    {"score": 0.92, "description": "COMP IMPELLER END RADIAL A"},
    {"score": 0.90, "description": "COMP IMPELLER END RADIAL B"}
]
matcher = QueryMatcher("comp imp end radial a", "description", ["description", "alias"])
matcher.should_use_llm(fuzzy_search_result)
```

#### Output
```python
True
```
---

## 3. LLM Reranking (`llm_rerank.py`)

### Function

```python
async select_best_match_llm(self, fuzzy_search_result: List[Dict])
```
### Inputs

| Parameter            | Type       | Description                                          |
| -------------------- | ---------- | ---------------------------------------------------- |
| fuzzy_search_result  | List[Dict] | Output from `fuzzy_search`                           |

### LLM Structred Output Schema
```python
class ScoreItem(BaseModel):
    search_column_value: str    # search column value
    score: float  # 0 to 1

class LLMResponse(BaseModel):
    scores: List[ScoreItem]
```

### Retry Logic
```python
await asyncio.sleep(0.5 * (2 ** attempt))
```
| Attempt | Delay |
| ------- | ----- |
| 1       | 0.5s  |
| 2       | 1s    |
| 3       | 2s    |


### Example Input

```python
fuzzy_search_result = [
  {
    "alias": "35_VI_C7302A",
    "description": "COMP IMPELLER END RADIAL A",
    "score": 0.92
  },
  {
    "alias": "35_VI_C7302B",
    "description": "COMP IMPELLER END RADIAL B",
    "score": 0.90
  }
]
matcher = QueryMatcher("comp imp end radial a", "description", ["description", "alias"])
best_match, _ = await matcher.select_best_match_llm(fuzzy_search_result=fuzzy_search_result)
```
### Example Output (Single Best Match)

```python
{
  "alias": "35_VI_C7302A",
  "description": "COMP IMPELLER END RADIAL A",
  "score": 0.92
}
```

### Example Output (Ambiguous)

```python
[
  {
    "alias": "35_VI_C7302A",
    "description": "COMP IMPELLER END RADIAL A",
    "score": 0.92
  },
  {
    "alias": "35_VI_C7302B",
    "description": "COMP IMPELLER END RADIAL B",
    "score": 0.90
  }
]
```