from locust import HttpUser, task, between

class SpamAppUser(HttpUser):
    wait_time = between(1, 2)

    @task
    def test_spam_api(self):
        # Ye aapka main API endpoint hai
        self.client.post("/api/score", json={
            "text": "Congratulations! You have won a 1000 dollar prize. Call now."
        })
