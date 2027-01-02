/* One viewer stays mounted. Snap to either edge to use its existing
   navigation, including lazy Review loading and sibling skipping. */
(() => {
    function sequence(modal) {
        if (modal.dataset.reviewLazy) {
            const tile = [...document.querySelectorAll('[data-tile-image][data-modal-target]')]
                .find(item => item.dataset.modalTarget === '#' + modal.id);
            const card = tile?.closest('[data-review-grid-card]');
            const photos = new Map();
            card?.querySelectorAll('[data-tile-image][data-modal-target]').forEach(item => {
                const name = item.closest('.review-grid__tile').dataset.imageFilename;
                if (!photos.has(name) || item === tile) photos.set(name, item);
            });
            return [[...photos.values()], tile];
        }
        const scope = modal.dataset.navScope;
        const group = modal.dataset.modalGroup;
        const items = [...document.querySelectorAll('.gallery-modal')].filter(item =>
            scope ? item.dataset.navScope === scope : item.dataset.modalGroup === group);
        if (scope) items.sort((a,b) => Number(a.dataset.navIndex) - Number(b.dataset.navIndex));
        if (scope || !group || group.startsWith('obs')) return [items, modal];
        const photos = new Map();
        items.forEach(item => {
            const key = item.dataset.imagePath || item.id;
            if (!photos.has(key) || item === modal) photos.set(key, item);
        });
        return [[...photos.values()], modal];
    }

    document.addEventListener('shown.bs.modal', event => {
        const modal = event.target;
        if (!modal.matches('.gallery-modal')) return;
        const stage = modal.querySelector('.wm-modal__image');
        const nav = modal.querySelector('.modal-action-bar__nav');
        if (!stage || !nav) return;
        const [items, current] = sequence(modal);
        if (items.length < 2 || !current) return;
        const label = document.createElement('span');
        label.className = 'photo-position';
        label.textContent = (items.indexOf(current) + 1) + ' / ' + items.length;
        nav.querySelector('.next-btn').before(label);
        stage.classList.add('photo-snap');
        const center = () => { stage.scrollLeft = stage.clientWidth; };
        center();
        const resize = new ResizeObserver(center);
        resize.observe(stage);
        let timer;
        function settle() {
            const width = stage.clientWidth;
            if (!width || Math.abs(stage.scrollLeft - width) < width * .8) return;
            const next = stage.scrollLeft > width;
            center();
            if (!modal.matches('.show') || modal.querySelector('.is-editing,.wm-image-viewer--zoomed,.wm-clip-player')) return;
            nav.querySelector(next ? '.next-btn' : '.prev-btn').click();
        }
        function scroll() {
            clearTimeout(timer);
            timer = setTimeout(settle, 140);
        }
        stage.addEventListener('scroll', scroll, {passive: true});
        modal.addEventListener('hidden.bs.modal', () => {
            clearTimeout(timer);
            resize.disconnect();
            stage.removeEventListener('scroll', scroll);
            stage.classList.remove('photo-snap');
            label.remove();
        }, {once: true});
    });
})();
