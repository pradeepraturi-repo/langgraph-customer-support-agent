import streamlit as st

from customer_support_agent.agent import graph


# -----------------------------------
# Page configuration
# -----------------------------------

st.set_page_config(
    page_title="AI Customer Support Agent",
    page_icon="🎧",
    layout="centered"
)


# -----------------------------------
# Application heading
# -----------------------------------

st.title("🎧 AI Customer Support Assistant")

st.write(
    "Welcome! Enter your question or describe your "
    "issue. Our AI assistant will help you."
)


# -----------------------------------
# Customer query input
# -----------------------------------

with st.form("customer_support_form"):

    customer_query = st.text_area(
        "Enter your customer support query",
        placeholder=(
            "Example: I was charged twice for my subscription."
        ),
        height=150
    )

    submit_button = st.form_submit_button(
        "Submit Query",
        use_container_width=True
    )


# -----------------------------------
# Execute LangGraph workflow
# -----------------------------------

if submit_button:

    if not customer_query.strip():

        st.warning("Please enter a customer support query.")

    else:

        initial_state = {
            "customer_query": customer_query.strip()
        }

        try:

            with st.spinner(
                "Processing your query. Please wait..."
            ):

                result = graph.invoke(initial_state)

            # -----------------------------------
            # Display final result
            # -----------------------------------

            st.success("Your support query has been processed!")

            st.subheader("Ticket Details")

            st.write("**Customer Query:**")
            st.write(result["customer_query"])

            st.write("**Ticket Category:**")
            st.info(result["ticket_category"])

            st.write("**Support Response:**")
            st.markdown(result["response"])

            st.write("**Ticket Status:**")
            st.success(result["status"])

        except Exception as error:

            st.error(
                "An error occurred while processing your query."
            )

            st.caption(str(error))
