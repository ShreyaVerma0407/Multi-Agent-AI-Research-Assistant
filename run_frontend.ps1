# Store the path of the frontend environment file in a variable.
$envFile = "frontend\.env"

# Check whether the frontend .env file exists.
if (-not (Test-Path $envFile)) {

    # Display an error if the file does not exist.
    Write-Error "Create frontend\.env first (see frontend\.env.example)"

    # Exit the script with status code 1 (indicates failure).
    exit 1
}

# Read the .env file and find the first line containing BACKEND_URL=.
$line = Get-Content $envFile | Where-Object { $_ -match '^\s*BACKEND_URL\s*=' } | Select-Object -First 1

# Extract only the backend URL from that line.
# Remove BACKEND_URL=, extra spaces and surrounding single/double quotes.
$url = ($line -replace '^\s*BACKEND_URL\s*=\s*', '').Trim().Trim('"').Trim("'")

# Check whether the extracted URL is empty.
if (-not $url) {

    # Display an error if BACKEND_URL is missing.
    Write-Error "BACKEND_URL is missing in frontend\.env"

    # Stop the script because the backend URL is required.
    exit 1
}

# Create or overwrite frontend/js/env.js.
# Store the backend URL in a JavaScript global variable.
Set-Content -Path "frontend\js\env.js" -Value "window.BACKEND_URL = '$url';" -Encoding ascii

# Display the backend URL that the frontend will use.
Write-Host "Frontend will call: $url"

# Change the current working directory to the frontend folder.
Set-Location frontend

# Start Python's built-in HTTP server on port 5500.
python -m http.server 5500