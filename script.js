// script.js
document.addEventListener('DOMContentLoaded', function() {
    // Make upload area clickable
    const imagePreview = document.getElementById('image-preview');
    const fileInput = document.getElementById('xray-upload');

    imagePreview.addEventListener('click', function() {
        fileInput.click();
    });

    // Handle drag and drop
    imagePreview.addEventListener('dragover', function(e) {
        e.preventDefault();
        this.style.borderColor = '#28a745';
        this.style.background = '#d4edda';
    });

    imagePreview.addEventListener('dragleave', function(e) {
        e.preventDefault();
        this.style.borderColor = '#667eea';
        this.style.background = '#f8f9fa';
    });

    imagePreview.addEventListener('drop', function(e) {
        e.preventDefault();
        this.style.borderColor = '#667eea';
        this.style.background = '#f8f9fa';

        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFile(files[0]);
        }
    });
});

function handleFileUpload(event) {
    const file = event.target.files[0];
    if (file) {
        handleFile(file);
    }
}

function handleFile(file) {
    // Validate file type
    if (!file.type.startsWith('image/')) {
        alert('Please upload an image file.');
        return;
    }

    // Display image preview
    const reader = new FileReader();
    reader.onload = function(e) {
        const imagePreview = document.getElementById('image-preview');
        imagePreview.innerHTML = `<img src="${e.target.result}" alt="Uploaded X-ray">`;

        // Show results section
        document.getElementById('results').style.display = 'block';

        // Simulate AI analysis
        simulateAnalysis();
    };
    reader.readAsDataURL(file);
}

function simulateAnalysis() {
    const predictionText = document.getElementById('prediction-text');
    const confidenceText = document.getElementById('confidence-text');
    const confidenceBar = document.getElementById('confidence-bar');
    const resultCard = document.querySelector('.result-card');

    // Show analyzing state
    predictionText.textContent = 'Analyzing X-ray...';
    confidenceText.textContent = 'Confidence: --';
    confidenceBar.style.width = '0%';
    resultCard.classList.remove('pneumonia');

    // Simulate processing time
    setTimeout(() => {
        // Generate random prediction (for demo purposes)
        // In real implementation, this would call the ML model
        const isPneumonia = Math.random() > 0.6; // 40% chance of pneumonia for demo
        const confidence = Math.random() * 0.3 + 0.7; // 70-100% confidence

        if (isPneumonia) {
            predictionText.textContent = '🚨 Pneumonia Detected';
            resultCard.classList.add('pneumonia');
        } else {
            predictionText.textContent = '✅ Normal (No Pneumonia)';
            resultCard.classList.remove('pneumonia');
        }

        confidenceText.textContent = `Confidence: ${(confidence * 100).toFixed(1)}%`;
        confidenceBar.style.width = `${confidence * 100}%`;

        // Add disclaimer animation
        setTimeout(() => {
            alert('⚠️ IMPORTANT: This is a demonstration only. For real medical diagnosis, please consult a qualified healthcare professional.');
        }, 1000);

    }, 2000); // 2 second analysis time
}

// Add some interactive elements
document.addEventListener('DOMContentLoaded', function() {
    // Add hover effects to info cards
    const infoCards = document.querySelectorAll('.info-card');
    infoCards.forEach(card => {
        card.addEventListener('mouseenter', function() {
            this.style.transform = 'translateY(-5px)';
            this.style.transition = 'transform 0.3s ease';
        });

        card.addEventListener('mouseleave', function() {
            this.style.transform = 'translateY(0)';
        });
    });
});