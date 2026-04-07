import pandas as pd
import asyncio

from query_matching_utility import QueryMatcher


# Load Test Excel
file_path = "fuzzy_LLM_testing_data - Copy.xlsx"

db_df = pd.read_excel(file_path, sheet_name="db_data").fillna("")
query_df = pd.read_excel(file_path, sheet_name="query").fillna("")

descriptions = db_df["description"].tolist()
aliases = db_df["alias"].tolist()
equipment_ids = db_df["equipment_id"].tolist()

queries = query_df["query"].tolist()
query_answer_map = dict(zip(query_df["query"], query_df["expected"]))


# Main function for test
async def run_test():
    rows = []
    for tool_extracted_param in queries:
        print("query------------------>", tool_extracted_param)
        # ----------- (for testing only) fetch expected description for output comparision -------
        expected = query_answer_map.get(tool_extracted_param)
        expected_desc_row = db_df.loc[db_df["alias"] == expected, "description"].values
        expected_description = expected_desc_row[0] if len(expected_desc_row) > 0 else None
        #-----------------------------------------------------------------------------------------

        # ======== create object for query matcher ================
        query_matcher_instance = QueryMatcher(tool_extracted_param, 'description', ["description", "alias"])
        # call resolve_query to runn fuzzy search & llm
        final_result, llm_response, fuzzy_search_result = await query_matcher_instance.resolve_query(db_df)

        # print("\nfinal_result---->",final_result)

        # -----------------------------------Accuracy -----------------------------------------------------------------
        if isinstance(final_result, dict):
            result_descriptions = [final_result.get("description")]
        elif isinstance(final_result, list):
            result_descriptions = [
                item.get("description") for item in final_result
            ]
        else:
            result_descriptions = []

        rows.append({
            "tool_extracted_param": tool_extracted_param,
            "expected_description": expected_description,
            "final_result" : final_result,
            "fuzzy_search_result" : fuzzy_search_result,
            "llm_response" : llm_response,
            "final_result_correct":  (not expected_description and not result_descriptions) or (expected_description in result_descriptions)
        })

    df = pd.DataFrame(rows)

    # =================== Summary ==============
    summary_df = pd.DataFrame([
        {
            "Metric": "Accuracy",
            "QueryMatcher": df["final_result_correct"].mean()
        }
    ])

    # save output
    with pd.ExcelWriter("fuzzy_LLM_testing_data - Copy.xlsx",  engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:
        df.to_excel(writer, sheet_name="detailed_result_final", index=False)
        summary_df.to_excel(writer, sheet_name="summary_final", index=False)

    print("Done! Check fuzzy_LLM_testing_data.xlsx")


# run
asyncio.run(run_test())

