FROM python:3.10-slim

WORKDIR /app

# Copy the requirements file into the container at /app
COPY ./requirements.txt /app/requirements.txt

# Install any needed packages specified in requirements.txt
RUN pip install --no-cache-dir --upgrade -r /app/requirements.txt

# Copy the rest of the application's code into the container
COPY ./src /app/src
COPY ./data /app/data
COPY ./vectorstores /app/vectorstores

# Make port 8000 available to the world outside this container
EXPOSE 8000

# Run the ingestion script to ensure the vector store is present (optional, can be pre-built)
# This step is commented out because we assume you've already run it and copied the result.
# If you want the build to be self-contained, uncomment it.
# RUN python /apsp/src/ingestion.py

# Define the command to run your app using uvicorn
# We use 0.0.0.0 to make it accessible from outside the container
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]