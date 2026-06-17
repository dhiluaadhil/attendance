document.addEventListener("DOMContentLoaded", () => {
    const tableBody = document.querySelector("#attendance-table tbody");
    const modal = document.getElementById("new-face-modal");
    const nameInput = document.getElementById("new-person-name");
    const saveBtn = document.getElementById("save-btn");
    const discardBtn = document.getElementById("discard-btn");

    let isModalOpen = false;

    // Fetch and update logs every 2 seconds
    setInterval(fetchLogs, 2000);

    // Check for unknown faces every 2 seconds
    setInterval(checkStatus, 2000);

    function fetchLogs() {
        fetch('/api/logs')
            .then(res => res.json())
            .then(data => {
                tableBody.innerHTML = '';
                // Reverse data to show latest first
                data.reverse().forEach(record => {
                    const row = document.createElement('tr');
                    row.innerHTML = `
                        <td>${record['Name']}</td>
                        <td>${record['Date']}</td>
                        <td>${record['Period'] || ''}</td>
                        <td>${record['Entry Time'] || ''}</td>
                        <td>${record['Exit Time'] || ''}</td>
                    `;
                    tableBody.appendChild(row);
                });
            })
            .catch(err => console.error("Error fetching logs:", err));
    }

    function checkStatus() {
        if (isModalOpen) return;

        fetch('/api/status')
            .then(res => res.json())
            .then(data => {
                if (data.unknown_face_detected) {
                    isModalOpen = true;
                    modal.classList.add('show');
                    nameInput.focus();
                }
            })
            .catch(err => console.error("Error checking status:", err));
    }

    saveBtn.addEventListener('click', () => {
        const name = nameInput.value.trim();
        if (!name) {
            alert("Please enter a name.");
            return;
        }

        fetch('/api/add_face', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ name: name })
        })
        .then(res => res.json())
        .then(data => {
            if (data.success) {
                closeModal();
            } else {
                alert("Error saving face: " + data.error);
            }
        });
    });

    discardBtn.addEventListener('click', () => {
        fetch('/api/discard_face', { method: 'POST' })
            .then(() => {
                closeModal();
            });
    });

    function closeModal() {
        modal.classList.remove('show');
        nameInput.value = '';
        setTimeout(() => {
            isModalOpen = false;
        }, 1000);
    }
});
