document.addEventListener('DOMContentLoaded', function() {
    let currentImages = [];
    let currentIndex = 0;
    let currentFaceId = "";

    const lightbox = document.getElementById('lightbox');
    const lightboxImg = document.getElementById('lightbox-img');
    const captionId = document.getElementById('caption-id');
    const deleteBtn = document.getElementById('lightbox-delete-btn');

    if (!lightbox) return;

    // 1. OPENER
    document.addEventListener('click', function (e) {
        if (e.target.classList.contains('lightbox-trigger')) {
            currentFaceId = e.target.getAttribute('data-face-id');
            currentImages = JSON.parse(e.target.getAttribute('data-images'));
            currentIndex = parseInt(e.target.getAttribute('data-index'));
            
            updateLightbox();
            lightbox.style.display = 'flex';
            document.body.style.overflow = 'hidden';
        }
    });

    // 2. NAVIGATION (Arrows)
    // We attach these directly to the IDs to avoid any bubbling issues
    document.getElementById('prev-btn').addEventListener('click', function(e) {
        e.preventDefault();
        e.stopPropagation(); // Stops the click from hitting the background
        changeImage(-1);
    });

    document.getElementById('next-btn').addEventListener('click', function(e) {
        e.preventDefault();
        e.stopPropagation(); // Stops the click from hitting the background
        changeImage(1);
    });

    // 3. CLOSER (Background and X only)
    lightbox.addEventListener('click', function(e) {
        // GUARD: If the user clicked the arrows or the image, DO NOTHING
        if (e.target.closest('.nav-btn') || e.target.id === 'lightbox-img') {
            return; 
        }

        // Only close if clicking the background div or the X button
        if (e.target === lightbox || e.target.classList.contains('close-btn')) {
            lightbox.style.display = 'none';
            document.body.style.overflow = 'auto';
        }
    });

    function changeImage(step) {
        if (currentImages.length <= 1) return;
        currentIndex = (currentIndex + step + currentImages.length) % currentImages.length;
        updateLightbox();
    }

    function updateLightbox() {
        if (!currentImages.length) return;
        const imagePath = currentImages[currentIndex];
        const filename = imagePath.split(/[\\/]/).pop();
        lightboxImg.src = `/detected_faces/${filename}`;
        if (deleteBtn) {
            deleteBtn.dataset.faceId = currentFaceId;
            deleteBtn.dataset.imagePath = imagePath;
        }
        captionId.innerHTML = `IDENTITY ID: ${currentFaceId} <br> 
                               <span style="font-size: 0.8rem; color: #94a3b8">
                               Sample ${currentIndex + 1} of ${currentImages.length}
                               </span>`;
    }

    // 5. DELETE BUTTON
    if (deleteBtn) {
        deleteBtn.addEventListener('click', function(e) {
            e.stopPropagation();
            if (typeof window.deleteSampleImage === 'function') {
                window.deleteSampleImage(this.dataset.faceId, this.dataset.imagePath);
            }
        });
    }

    // 4. KEYBOARD
    document.addEventListener('keydown', (e) => {
        if (lightbox.style.display === 'flex') {
            if (e.key === "ArrowLeft") changeImage(-1);
            if (e.key === "ArrowRight") changeImage(1);
            if (e.key === "Escape") {
                lightbox.style.display = 'none';
                document.body.style.overflow = 'auto';
            }
        }
    });
});