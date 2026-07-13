document.getElementById('predictionForm').addEventListener('submit', async (e) => {
    e.preventDefault();

    const resultDiv = document.getElementById('result');
    const statusHeader = document.getElementById('statusHeader');
    const probText = document.getElementById('probabilityText');
    resultDiv.style.display = 'none';

    // Pack input form values into a JSON payload
    const payload = {
        dependents: document.getElementById('dependents').value,
        education: document.getElementById('education').value,
        self_employed: document.getElementById('self_employed').value,
        income: document.getElementById('income').value,
        loan_amount: document.getElementById('loan_amount').value,
        loan_term: document.getElementById('loan_term').value,
        cibil_score: document.getElementById('cibil_score').value,
        residential_assets: document.getElementById('residential_assets').value,
        commercial_assets: document.getElementById('commercial_assets').value,
        luxury_assets: document.getElementById('luxury_assets').value,
        bank_assets: document.getElementById('bank_assets').value
    };

    try {
        // Send POST request containing payload to the prediction endpoint
        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        const result = await response.json();
        
        resultDiv.style.display = 'block';
        if (result.approved) {
            resultDiv.className = 'success';
            statusHeader.innerText = 'APPLICATION APPROVED';
            probText.innerText = `Approval Confidence: ${result.approval_probability.toFixed(2)}% | Rejection Risk: ${result.rejection_probability.toFixed(2)}%`;
        } else {
            resultDiv.className = 'danger';
            statusHeader.innerText = 'APPLICATION REJECTED';
            probText.innerText = `Approval Confidence: ${result.approval_probability.toFixed(2)}% | Rejection Risk: ${result.rejection_probability.toFixed(2)}%`;
        }
    } catch (err) {
        resultDiv.style.display = 'block';
        resultDiv.className = 'danger';
        statusHeader.innerText = 'Error processing eligibility.';
        probText.innerText = '';
        console.error(err);
    }
});
