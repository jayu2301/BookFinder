
const searchInput = document.getElementById("searchInput");
const searchButton = document.getElementById("searchButton");
const searchResults = document.getElementById("searchResults");

const selectedSection = document.getElementById("selectedSection");
const selectedBookContainer = document.getElementById("selectedBook");
const clearSelectionButton = document.getElementById("clearSelection");

const recommendButton = document.getElementById("recommendButton");
const userIdInput = document.getElementById("userId");

const recommendationSection = document.getElementById("recommendationSection");
const recommendationResults = document.getElementById("recommendationResults");

const statusMessage = document.getElementById("statusMessage");

let selectedBook = null;
let searchTimer = null;
let searchController = null;


// ------------------------------
// PLACEHOLDER IMAGE
// ------------------------------

const placeholderImage =
    "https://placehold.co/160x230?text=No+Cover";


// ------------------------------
// STATUS MESSAGE
// ------------------------------

function showStatus(message, isError = false) {

    statusMessage.textContent = message;

    statusMessage.style.color = isError
        ? "#b84b42"
        : "#777b72";

}


// ------------------------------
// SEARCH BOOKS
// ------------------------------

async function searchBooks() {

    const query = searchInput.value.trim();

    if (query.length < 2) {

        searchResults.replaceChildren();
        return;

    }

    if (searchController) {
        searchController.abort();
    }

    searchController = new AbortController();

    searchResults.replaceChildren();

    const loading = document.createElement("div");
    loading.className = "search-empty";
    loading.textContent = "Searching books...";
    searchResults.appendChild(loading);

    try {

        const response = await fetch(
            `/api/search?q=${encodeURIComponent(query)}`,
            { signal: searchController.signal }
        );

        if (!response.ok) {
            throw new Error("Search request failed.");
        }

        const books = await response.json();

        displaySearchResults(books);

    } catch (error) {

        if (error.name === "AbortError") return;

        searchResults.replaceChildren();
        showStatus("Unable to search books. Please try again.", true);

    }

}


// ------------------------------
// DISPLAY SEARCH RESULTS
// ------------------------------

function displaySearchResults(books) {

    searchResults.replaceChildren();

    if (!books.length) {

        const empty = document.createElement("div");
        empty.className = "search-empty";
        empty.textContent = "No books found. Try another title.";

        searchResults.appendChild(empty);
        return;

    }

    books.forEach(book => {

        const item = document.createElement("div");
        item.className = "search-result-item";

        const image = document.createElement("img");
        image.src = book.cover || placeholderImage;
        image.alt = "Book cover";
        image.onerror = () => {
            image.onerror = null;
            image.src = placeholderImage;
        };

        const details = document.createElement("div");

        const title = document.createElement("h4");
        title.textContent = book.title;

        const author = document.createElement("p");
        author.textContent = book.author;

        details.append(title, author);
        item.append(image, details);

        item.addEventListener("click", () => {

            selectBook(book);

        });

        searchResults.appendChild(item);

    });

}


// ------------------------------
// SELECT A BOOK
// ------------------------------

function selectBook(book) {

    selectedBook = book;

    searchInput.value = book.title;

    searchResults.replaceChildren();

    selectedSection.classList.remove("hidden");

    recommendationSection.classList.add("hidden");
    recommendationResults.replaceChildren();

    userIdInput.value = "";

    selectedBookContainer.replaceChildren();

    const image = document.createElement("img");
    image.src = book.cover || placeholderImage;
    image.alt = book.title + " cover";

    image.onerror = () => {
        image.onerror = null;
        image.src = placeholderImage;
    };

    const details = document.createElement("div");

    const title = document.createElement("h3");
    title.textContent = book.title;

    const author = document.createElement("p");
    author.textContent = "Author: " + book.author;

    const year = document.createElement("p");
    year.textContent = "Published: " + book.year;

    const publisher = document.createElement("p");
    publisher.textContent = "Publisher: " + book.publisher;

    details.append(title, author, year, publisher);

    selectedBookContainer.append(image, details);

    showStatus("");

    selectedSection.scrollIntoView({
        behavior: "smooth",
        block: "center"
    });

}


// ------------------------------
// GENERATE RECOMMENDATIONS
// ------------------------------

async function generateRecommendations() {

    if (!selectedBook) {

        showStatus("Please select a book first.", true);
        return;

    }

    const userId = userIdInput.value.trim();

    recommendButton.disabled = true;
    recommendButton.textContent = "Finding your books...";

    recommendButton.classList.add("loading");

    recommendationSection.classList.add("hidden");
    recommendationResults.replaceChildren();

    showStatus("Our recommendation engine is working...");

    try {

        const response = await fetch("/api/recommend", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({

                isbn: selectedBook.isbn,
                user_id: userId

            })

        });

        const data = await response.json();

        if (!response.ok) {

            throw new Error(
                data.detail || "Recommendation failed."
            );

        }

        displayRecommendations(data);

    } catch (error) {

        showStatus(error.message, true);

    } finally {

        recommendButton.disabled = false;
        recommendButton.innerHTML =
            "<span>✦</span> Generate Recommendations";

        recommendButton.classList.remove("loading");

    }

}


// ------------------------------
// DISPLAY RECOMMENDATIONS
// ------------------------------

function displayRecommendations(books) {

    recommendationResults.replaceChildren();

    if (!books.length) {

        showStatus("No recommendations found for this book.");
        return;

    }

    books.forEach((book, index) => {

        const card = document.createElement("article");
        card.className = "book-card";

        const image = document.createElement("img");
        image.src = book.cover || placeholderImage;
        image.alt = book.title + " cover";

        image.onerror = () => {
            image.onerror = null;
            image.src = placeholderImage;
        };

        const info = document.createElement("div");
        info.className = "book-card-info";

        const title = document.createElement("h3");
        title.textContent = book.title;

        const author = document.createElement("p");
        author.textContent = book.author;

        const year = document.createElement("p");
        year.textContent = "Published: " + book.year;

        const number = document.createElement("p");
        number.textContent = `Recommendation #${index + 1}`;

        info.append(title, author, year, number);
        card.append(image, info);

        recommendationResults.appendChild(card);

    });

    recommendationSection.classList.remove("hidden");

    showStatus(
        `${books.length} book recommendations generated successfully.`
    );

    recommendationSection.scrollIntoView({
        behavior: "smooth",
        block: "start"
    });

}


// ------------------------------
// EVENT LISTENERS
// ------------------------------

// Search while typing with a small delay

searchInput.addEventListener("input", () => {

    clearTimeout(searchTimer);

    searchTimer = setTimeout(searchBooks, 350);

});


// Search button

searchButton.addEventListener("click", searchBooks);


// Enter key search

searchInput.addEventListener("keydown", event => {

    if (event.key === "Enter") {

        clearTimeout(searchTimer);
        searchBooks();

    }

});


// Clear selected book

clearSelectionButton.addEventListener("click", () => {

    selectedBook = null;

    selectedSection.classList.add("hidden");
    recommendationSection.classList.add("hidden");

    recommendationResults.replaceChildren();

    searchInput.value = "";
    userIdInput.value = "";

    showStatus("");

    searchInput.focus();

});


// Generate recommendations

recommendButton.addEventListener(
    "click",
    generateRecommendations
);


// ------------------------------
// INITIAL MESSAGE
// ------------------------------

showStatus("Search for a book to get started.");
